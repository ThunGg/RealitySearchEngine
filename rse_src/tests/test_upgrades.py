"""Regression tests for framework boundaries, legacy data and HTTP/cache lifecycle."""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from pydantic import ValidationError

from rse.config import AppConfig
from rse.db import connect_database
from rse.db.migrate import upgrade_database
from rse.http import HttpPool
from rse.security.auth import AuthStore
from rse.web.application import WebApplication
from rse.web.geocoding import GeocodingService
from rse.web.schemas import source_adapter
from rse.web.tokens import OneMapTokenProvider, TokenFileStore


class UpgradeTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_config_environment_override_and_bad_values(self):
        (self.root / "config").mkdir()
        (self.root / "config/settings.json").write_text(
            '{"web":{"port":8100,"max_images_per_source":7}}'
        )
        with patch.dict(
            os.environ,
            {
                "RSE_WEB__PORT": "8200",
                "RSE_WEB__GEOCODE_CACHE_SIZE": "3",
                "RSE_CAPTURE__QUEUE_SIZE": "16",
            },
        ):
            config = AppConfig.load(root=self.root)
            self.assertEqual(config.web.port, 8200)
            self.assertEqual(config.capture.queue_size, 16)
            self.assertEqual(config.web.max_images_per_source, 7)
            self.assertEqual(config.web.geocode_cache_size, 3)
        for raw in [
            {"capture": {"interval": 0}},
            {"capture": {"conf": 2}},
            {"web": {"geocode_cache_size": 0}},
            {"web": {"geocode_cache_ttl_seconds": "nan"}},
            {"capture": {"unknown": 1}},
            {"paths": {"samples": "../escape"}},
        ]:
            with self.subTest(raw=raw):
                (self.root / "config/settings.json").write_text(json.dumps(raw))
                with self.assertRaises(ValueError):
                    AppConfig.load(root=self.root)

    def test_legacy_samples_backup_and_idempotent_migration(self):
        path = self.root / "samples #1.sqlite3"
        with contextlib.closing(sqlite3.connect(path)) as old:
            old.execute("PRAGMA journal_mode=WAL")
            old.execute(
                "CREATE TABLE samples (id INTEGER PRIMARY KEY, source_id TEXT NOT NULL, source_type TEXT NOT NULL, captured_at TEXT NOT NULL, detected_objects TEXT NOT NULL, detections TEXT NOT NULL, thumbnail_jpeg BLOB)"
            )
            old.execute(
                "INSERT INTO samples VALUES(42,'lta:1','lta','2026-10-18T00:00:00+00:00','{}','[]',?)",
                (b"thumb",),
            )
            old.commit()
            # Keep the original connection open to exercise backup of committed WAL data.
            upgrade_database(path, "samples")
        backup = Path(str(path) + ".pre-rse-v1.bak")
        self.assertTrue(backup.exists())
        before = backup.read_bytes()
        upgrade_database(path, "samples")
        self.assertEqual(backup.read_bytes(), before)
        with contextlib.closing(connect_database(path, readonly=True)) as conn:
            row = conn.execute("SELECT id,weather_objects,thumbnail_jpeg FROM samples").fetchone()
            self.assertEqual(tuple(row), (42, "{}", b"thumb"))
            self.assertEqual(
                conn.execute("SELECT version_num FROM alembic_version_samples").scalar_one(),
                "0003_claim_ownership",
            )
        with contextlib.closing(sqlite3.connect(backup)) as saved:
            self.assertEqual(saved.execute("SELECT id FROM samples").fetchone(), (42,))
            self.assertNotIn(
                "weather_objects", {r[1] for r in saved.execute("PRAGMA table_info(samples)")}
            )

    def test_legacy_encrypted_accounts_sessions_locations_preserved(self):
        import base64

        auth = AuthStore(self.root / "admins.db", self.root / "key")
        auth.create_key()
        salt = b"x" * 16
        index = auth._index("user", "owner")
        record = {
            "username": "owner",
            "role": 1,
            "salt": base64.b64encode(salt).decode(),
            "password_hash": base64.b64encode(
                auth.password_hash("owner-password-123", salt)
            ).decode(),
        }
        sealed = auth._seal(record, b"user:" + index)
        token_index = auth._index("session", "existing-token")
        expiry = int(time.time()) + 3600
        session = auth._seal(
            {"username": "owner", "role": 1, "csrf": "existing-csrf", "expires_at": expiry},
            b"session:" + token_index,
        )
        with contextlib.closing(sqlite3.connect(auth.database)) as old:
            old.execute(
                "CREATE TABLE users(username_index BLOB PRIMARY KEY,sealed_record BLOB NOT NULL)"
            )
            old.execute(
                "CREATE TABLE sessions(token_index BLOB PRIMARY KEY,sealed_record BLOB NOT NULL,expires_at INTEGER NOT NULL)"
            )
            old.execute("INSERT INTO users VALUES(?,?)", (index, sealed))
            old.execute("INSERT INTO sessions VALUES(?,?,?)", (token_index, session, expiry))
            old.commit()
        key = auth.key_file.read_bytes()
        self.assertEqual(auth.authenticate("owner", "owner-password-123")["role"], 1)
        self.assertEqual(auth.session("existing-token")["csrf"], "existing-csrf")
        self.assertEqual(auth.key_file.read_bytes(), key)
        with contextlib.closing(auth.connect()) as conn:
            self.assertEqual(conn.execute("SELECT sealed_record FROM users").scalar_one(), sealed)
            self.assertEqual(
                conn.execute("SELECT sealed_record FROM sessions").scalar_one(), session
            )
        locations = self.root / "locations.db"
        encrypted_location = auth.seal_location("manual:1", {"location_name": "Original"})
        with contextlib.closing(sqlite3.connect(locations)) as old:
            old.execute(
                "CREATE TABLE sources(source_id TEXT PRIMARY KEY,source_type TEXT NOT NULL,location_name TEXT,postal_code TEXT,latitude REAL,longitude REAL,updated_at TEXT NOT NULL,admin_override INTEGER NOT NULL DEFAULT 0,sealed_location BLOB)"
            )
            old.execute(
                "INSERT INTO sources VALUES('manual:1','manual',NULL,NULL,NULL,NULL,'now',1,?)",
                (encrypted_location,),
            )
            old.commit()
        upgrade_database(locations, "locations")
        with contextlib.closing(connect_database(locations, readonly=True)) as conn:
            self.assertEqual(
                conn.execute("SELECT sealed_location FROM sources").scalar_one(), encrypted_location
            )

    def test_migration_failure_rolls_back_and_keeps_backup(self):
        path = self.root / "invalid.db"
        with contextlib.closing(sqlite3.connect(path)) as old:
            old.execute(
                "CREATE TABLE samples(id INTEGER PRIMARY KEY,source_id TEXT,source_type TEXT,captured_at TEXT,detected_objects TEXT)"
            )
        with self.assertRaises(RuntimeError):
            upgrade_database(path, "samples")
        with contextlib.closing(sqlite3.connect(path)) as old:
            self.assertNotIn(
                "weather_objects", {r[1] for r in old.execute("PRAGMA table_info(samples)")}
            )
        self.assertTrue(Path(str(path) + ".pre-rse-v1.bak").exists())

    def test_transaction_rollback_and_parallel_first_open(self):
        path = self.root / "fresh.db"
        errors = []

        def worker():
            try:
                with contextlib.closing(connect_database(path, "locations")):
                    pass
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(errors, [])
        with contextlib.closing(connect_database(path, "locations")) as conn:
            with self.assertRaises(RuntimeError):
                with conn:
                    conn.execute("INSERT INTO capture_registry_meta VALUES ('rollback','x')")
                    raise RuntimeError("rollback")
            self.assertIsNone(
                conn.execute("SELECT * FROM capture_registry_meta WHERE name='rollback'").fetchone()
            )

    def test_geocoding_http_refresh_bounded_cache_and_expiry(self):
        now = [1000.0]
        calls = []
        token_file = self.root / "token.txt"
        (self.root / "onemap_credentials.txt").write_text(
            "email=user@example.invalid\npassword=secret\n"
        )
        TokenFileStore(token_file).write("old-token", 9000)

        def handler(request):
            calls.append(request)
            if request.method == "POST":
                return httpx.Response(
                    200, json={"access_token": "new-token", "expiry_timestamp": 9000}
                )
            if request.headers["Authorization"] == "old-token":
                return httpx.Response(401)
            code = request.url.params["searchVal"]
            return httpx.Response(
                200, json={"results": [{"POSTAL": code, "LATITUDE": "1.3", "LONGITUDE": "103.8"}]}
            )

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            provider = OneMapTokenProvider(token_file, http_client=client, clock=lambda: now[0])
            geocoder = GeocodingService(
                provider, http_client=client, cache_size=2, cache_ttl=10, timer=lambda: now[0]
            )
            self.assertEqual(geocoder.postal_coordinates("123456"), (1.3, 103.8))
            self.assertEqual(len(calls), 3)
            geocoder.postal_coordinates("123456")
            self.assertEqual(len(calls), 3)
            geocoder.postal_coordinates("234567")
            geocoder.postal_coordinates("345678")
            self.assertEqual(len(geocoder._cache), 2)
            now[0] += 11
            geocoder.postal_coordinates("345678")
            self.assertEqual(len(calls), 6)
            geocoder.close()
            self.assertFalse(client.is_closed)

    def test_http_pool_and_lta_image_limit(self):
        from rse.capture.transport import LtaHttpClient

        pool = HttpPool()
        client = pool.client
        self.assertIs(client, pool.client)
        pool.close()
        self.assertTrue(client.is_closed)
        with httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, content=b"1234"))
        ) as client:
            transport = LtaHttpClient(client)
            with patch("rse.capture.transport.MAX_IMAGE_BYTES", 3), self.assertRaises(ValueError):
                transport.download_image("https://example.invalid/camera.jpg")
            transport.close()
            self.assertFalse(client.is_closed)

    def test_request_contracts_openapi_and_secret_redaction(self):
        config = AppConfig.load(root=self.root)
        app = WebApplication(config, ranking=object())
        with TestClient(app.make_app(), base_url="http://127.0.0.1:8765") as client:
            schema = client.get("/openapi.json").json()
            for path, methods in schema["paths"].items():
                for method, spec in methods.items():
                    if method == "post":
                        self.assertIn("requestBody", spec, path)
                    self.assertIn(
                        "content",
                        spec["responses"][
                            str(201 if path == "/api/admin/users" and method == "post" else 200)
                        ],
                        path,
                    )
            response = client.post(
                "/api/admin/login",
                json={"username": "owner", "password": "secret" * 60},
                headers={"Origin": "http://127.0.0.1:8765"},
            )
            self.assertEqual(response.status_code, 400)
            self.assertNotIn("secret", response.text)
            response = client.post(
                "/api/search",
                content=iter([b"x" * 2048, b"x" * 2049]),
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(response.status_code, 400)
        self.assertEqual(
            source_adapter.validate_python(
                {
                    "mode": "add",
                    "source_id": "manual:1",
                    "source_type": "manual",
                    "latitude": "1.3",
                    "longitude": "103.8",
                    "postal_code": "",
                }
            ).latitude,
            1.3,
        )
        for change in [
            {"latitude": True},
            {"latitude": "nan"},
            {"youtube_url": "https://evil.invalid/v", "source_type": "youtube"},
        ]:
            with self.assertRaises(ValidationError):
                source_adapter.validate_python(
                    {"mode": "add", "source_id": "manual:1", "source_type": "manual", **change}
                )
