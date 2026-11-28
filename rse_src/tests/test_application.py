"""Offline regression and integration checks; fixture data is NOT production data."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from rse.capture.inference import load_yolo_classes
from rse.capture.models import Frame
from rse.capture.storage import (
    open_database,
    store_sample,
)
from rse.config import AppConfig
from rse.ranking.repository import CameraReadRepository
from rse.ranking.service import RankingService
from rse.scoring.service import ScoringService
from rse.security.auth import AuthError, AuthStore
from rse.web.application import LoginRateLimiter, WebApplication
from rse.web.tokens import OneMapTokenProvider, TokenFileStore

PROJECT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures"


class LocalTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = AppConfig.load(root=self.root)
        self.config = replace(
            self.config,
            paths=replace(
                self.config.paths,
                admin_key=self.root / "private.key",
                onemap_token=self.root / "token.txt",
                client=PROJECT / "web/client.html",
            ),
        )


class ConfigurationTests(LocalTest):
    def test_admin_session_duration_configuration(self):
        self.assertEqual(self.config.web.admin_session_max_duration_seconds, 28800)
        config_file = self.root / "settings.json"
        config_file.write_text(json.dumps({"web": {"admin_session_max_duration_seconds": 90}}))
        self.assertEqual(
            AppConfig.load(config_file, root=self.root).web.admin_session_max_duration_seconds, 90
        )
        with patch.dict(os.environ, {"RSE_WEB__ADMIN_SESSION_MAX_DURATION_SECONDS": "120"}):
            self.assertEqual(
                AppConfig.load(config_file, root=self.root).web.admin_session_max_duration_seconds,
                120,
            )
        for invalid in (0, -1, True, 1.5, float("inf"), "invalid"):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                replace(self.config.web, admin_session_max_duration_seconds=invalid)

    def test_paths_independent_of_working_directory(self):
        before = os.getcwd()
        try:
            os.chdir(self.root)
            self.assertEqual(
                AppConfig.load(root=PROJECT).paths.samples,
                PROJECT / "data/runtime/camera_samples.sqlite3",
            )
        finally:
            os.chdir(before)

    def test_configuration_typo_rejected(self):
        path = self.root / "bad.json"
        path.write_text('{"paths":{"sampels":"foo"}}')
        with self.assertRaises(ValueError):
            AppConfig.load(path, root=self.root)

    def test_imports_do_not_load_models_or_call_network(self):
        code = """import sys
from unittest.mock import patch
with patch('urllib.request.urlopen', side_effect=AssertionError('network during import')):
    from rse.web.application import WebApplication
    from rse.config import AppConfig
    app=WebApplication(AppConfig.load())
    from rse.capture.application import CaptureApplication
assert 'torch' not in sys.modules
assert 'transformers' not in sys.modules
print('ok')
"""
        env = dict(os.environ, PYTHONPATH=str(PROJECT))
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_youtube_child_from_unrelated_directory(self):
        result = subprocess.run(
            [sys.executable, str(PROJECT / "run_capture.py"), "_grab", "--check-import"],
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("youtube-worker-import-ok", result.stdout)

    def test_capture_help_does_not_require_torch(self):
        result = subprocess.run(
            [sys.executable, str(PROJECT / "run_capture.py"), "--help"],
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--weather-threshold", result.stdout)


class ScoringTests(LocalTest):
    @patch.dict("sys.modules", {"rapidfuzz.fuzz": None})
    def test_original_scorer_baselines(self):
        service = ScoringService(self.config)
        options = dict(
            relations_path=FIXTURES / "relations.jsonl",
            quantities_path=FIXTURES / "quantities.jsonl",
            semantic_mapping=False,
            scene_fallback=False,
        )
        cases = json.loads((FIXTURES / "score_baselines.json").read_text())
        for case in cases:
            with self.subTest(query=case["query"]):
                actual = service.score(case["query"], case["objects"], **options)
                actual.pop("query_routing")  # Compare unchanged scoring fields.
                self.assertEqual(actual, case["expected"])
                replay = service.score(actual["DNew"], case["objects"], **options)
                self.assertEqual(replay["similarity_score"], actual["similarity_score"])
        self.assertEqual(len(service._engines), 1)

    def test_independent_scorer_caches(self):
        a, b = ScoringService(self.config), ScoringService(self.config)
        self.assertIsNot(a._engines, b._engines)

    def test_class_allowlist_preserves_ids(self):
        path = self.root / "labels.json"
        path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "original_class_count": 4585,
                    "allowed_class_count": 2,
                    "classes": {"4": "person", "87": "car"},
                }
            )
        )
        self.assertEqual(load_yolo_classes(path), {4: "person", 87: "car"})
        path.write_text("{}")
        with self.assertRaises(ValueError):
            load_yolo_classes(path)


class RepositoryTests(LocalTest):
    def test_temporal_boundaries_weather_and_retention(self):
        now = datetime(2026, 10, 12, tzinfo=timezone.utc)
        path = self.config.paths.samples
        with contextlib.closing(open_database(path)) as conn:
            for age in [-1, 0, 59.999, 60, 3599.999, 3600]:
                frame = Frame(str(age), "lta", (now - timedelta(seconds=age)).isoformat(), b"jpeg")
                store_sample(conn, frame, {"car": 1}, [], None, 60, {"rain": "$Any$No"})
            for n in range(5):
                store_sample(
                    conn,
                    Frame("retained", "lta", now.isoformat(), b"jpeg"),
                    {"car": n},
                    [],
                    None,
                    2,
                )
            self.assertEqual(
                conn.execute("select count(*) from samples where source_id='retained'").fetchone()[
                    0
                ],
                1,
            )
        repo = CameraReadRepository(path, self.config.paths.locations)
        rows = repo.samples_in_scope(0, 59, reference_time=now)
        self.assertEqual({r["source_id"] for r in rows}, {"0", "59.999", "60", "retained"})
        self.assertEqual(next(r for r in rows if r["source_id"] == "60")["age_minute"], 1)
        self.assertEqual(
            next(r for r in rows if r["source_id"] == "0")["yolo_objects"]["rain"], "$Any$No"
        )
        with self.assertRaises(ValueError):
            repo.samples_in_scope(0, 59, reference_time=now.replace(tzinfo=None))

    def test_ranking_reuses_dnew_and_orders_mean_scores(self):
        now = datetime.now(timezone.utc)
        with contextlib.closing(open_database(self.config.paths.samples)) as conn:
            for source, count in [("a", 1), ("a", 3), ("b", 4)]:
                store_sample(
                    conn, Frame(source, "lta", now.isoformat(), b"x"), {"car": count}, [], None
                )
        calls = []

        def score(query, objects):
            calls.append(query)
            return {"similarity_score": objects["car"] / 4, "DNew": {"compiled": "query"}}

        rank = RankingService(
            CameraReadRepository(self.config.paths.samples, self.config.paths.locations),
            lambda q: {"start": 0, "end": 59},
            score,
        )
        result = rank.rank("two cars", reference_time=now)
        self.assertIsInstance(calls[0], str)
        self.assertTrue(all(isinstance(q, dict) for q in calls[1:]))
        self.assertEqual([s["source_id"] for s in result["sources"]], ["b", "a"])
        self.assertEqual(result["sources"][1]["mean_score"], 0.25)


class SecurityTests(LocalTest):
    def test_key_accounts_sessions_and_reset(self):
        store = AuthStore(self.config.paths.admins, self.config.paths.admin_key)
        store.create_key()
        original = store.key()
        with self.assertRaises(FileExistsError):
            store.create_key()
        self.assertEqual(original, store.key())
        store.add_user("owner", "owner-password-123", 1)
        store.add_user("helper", "helper-password-123", 2)
        self.assertIsNone(store.authenticate("helper", "wrong"))
        user = store.authenticate("helper", "helper-password-123")
        token, _ = store.issue_session(user)
        self.assertEqual(store.session(token)["role"], 2)
        store.reset_level2_password("helper", "replacement-password-123")
        self.assertIsNone(store.session(token))
        self.assertIsNotNone(store.authenticate("helper", "replacement-password-123"))
        with self.assertRaises(AuthError):
            store.reset_level2_password("owner", "replacement-password-123")
        store.delete_level2_user("helper")
        self.assertEqual(store.list_level2_users(), [])
        sealed = store.seal_location("lta:1", {"postal_code": "123456"})
        self.assertEqual(store.open_location("lta:1", sealed), {"postal_code": "123456"})
        with self.assertRaises(Exception):
            store.open_location("lta:2", sealed)

    def test_rate_limit_expiry_and_independent_instances(self):
        clock = [100.0]
        a = LoginRateLimiter(lambda: clock[0])
        b = LoginRateLimiter(lambda: clock[0])
        for _ in range(5):
            a.failed("x")
        self.assertTrue(a.blocked("x"))
        self.assertFalse(b.blocked("x"))
        clock[0] = 161
        self.assertFalse(a.blocked("x"))


class TokenTests(LocalTest):
    def test_legacy_token_requires_no_network(self):
        TokenFileStore(self.config.paths.onemap_token).write("existing-token", time.time() + 10000)
        provider = OneMapTokenProvider(
            self.config.paths.onemap_token,
            http_client=httpx.Client(
                transport=httpx.MockTransport(lambda request: self.fail("unexpected network"))
            ),
        )
        self.assertEqual(provider.get(), "existing-token")

    def test_token_refreshed_once_and_persisted_privately(self):
        calls = []

        def open_response(request, **kwargs):
            calls.append(request)
            return httpx.Response(
                200, json={"access_token": "test-only-token", "expiry_timestamp": 10000}
            )

        self.config.paths.onemap_token.with_name("onemap_credentials.txt").write_text(
            "email=example@test.invalid\npassword=test-only\n"
        )
        provider = OneMapTokenProvider(
            self.config.paths.onemap_token,
            http_client=httpx.Client(transport=httpx.MockTransport(open_response)),
            clock=lambda: 100,
        )
        self.assertEqual(provider.get(), "test-only-token")
        self.assertEqual(provider.get(), "test-only-token")
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.config.paths.onemap_token.stat().st_mode & 0o777, 0o600)


class WebTests(LocalTest):
    def make_web(self):
        class FakeRanking:
            def rank(self, q):
                return {
                    "query": q,
                    "sources": [],
                    "time_scope": {"start": 0, "end": 0, "selected_ages": [0]},
                    "reference_time": "2026-10-18T00:00:00+00:00",
                }

        config = replace(self.config, web=replace(self.config.web, port=0))
        app = WebApplication(config, ranking=FakeRanking())
        server = TestClient(app.make_app(), base_url="http://127.0.0.1:8765")
        server.__enter__()
        self.addCleanup(server.__exit__, None, None, None)
        return app, server

    def request(self, server, path, body=None, headers=None):
        response = server.request(
            "POST" if body is not None else "GET",
            path,
            json=body,
            headers=headers or {},
        )
        return response.status_code, response.headers, response.content

    def test_http_assets_search_validation_and_admin_csrf(self):
        app, server = self.make_web()
        for path in [
            "/",
            "/static/app.js",
            "/static/search.js",
            "/static/admin.js",
            "/static/styles.css",
        ]:
            with self.subTest(path=path):
                self.assertEqual(self.request(server, path)[0], 200)
        self.assertEqual(self.request(server, "/static/../../rse/config.py")[0], 404)
        self.assertEqual(self.request(server, "/api/search", {"query": "hello"})[0], 200)
        self.assertEqual(self.request(server, "/api/search", {"query": ""})[0], 400)
        self.assertEqual(self.request(server, "/api/admin/me")[0], 401)
        app.auth.create_key()
        app.auth.add_user("owner", "owner-password-123", 1)
        creds = {"username": "owner", "password": "owner-password-123"}
        self.assertEqual(self.request(server, "/api/admin/login", creds)[0], 403)
        headers = {"Origin": f"http://127.0.0.1:{server.base_url.port}"}
        status, reply, body = self.request(server, "/api/admin/login", creds, headers)
        self.assertEqual(status, 200, body)
        headers["Cookie"] = reply["Set-Cookie"].split(";")[0]
        self.assertEqual(
            self.request(
                server,
                "/api/admin/users",
                {"username": "help", "password": "helper-password-123"},
                headers,
            )[0],
            403,
        )
        headers["X-CSRF-Token"] = json.loads(body)["csrf_token"]
        self.assertEqual(
            self.request(
                server,
                "/api/admin/users",
                {"username": "help", "password": "helper-password-123"},
                headers,
            )[0],
            201,
        )
        data = {
            "mode": "add",
            "source_id": "youtube:test",
            "source_type": "youtube",
            "youtube_url": "https://www.youtube.com/watch?v=test",
            "location_name": "Test",
        }
        self.assertEqual(self.request(server, "/api/admin/sources", data, headers)[0], 201)
        sources = app.sources.list_sources()
        self.assertEqual(sources[0]["youtube_url"], data["youtube_url"])
        self.assertEqual(self.request(server, "/api/admin/logout", {}, headers)[0], 200)
        self.assertEqual(self.request(server, "/api/admin/me", headers=headers)[0], 401)

    def test_fastapi_validation_schema_and_headers(self):
        app, client = self.make_web()
        for raw in [
            b"",
            b"{",
            b"[]",
            b'{"query":123}',
            b'{"query":null}',
            b'{"query":"' + b"x" * 4096 + b'"}',
        ]:
            with self.subTest(raw=raw[:30]):
                response = client.post("/api/search", content=raw)
                self.assertEqual(response.status_code, 400)
                self.assertIn("error", response.json())
        response = client.post("/api/search", json={"query": "  hello  "})
        self.assertEqual(response.json()["query"], "hello")
        self.assertEqual(response.headers["x-frame-options"], "DENY")
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(client.get("/docs").status_code, 200)
        schema = client.get("/openapi.json").json()
        self.assertIn("/api/admin/users/reset", schema["paths"])
        self.assertIn("requestBody", schema["paths"]["/api/search"]["post"])
        self.assertEqual(client.get("/missing").json(), {"error": "Not Found"})

    def test_absolute_session_timeout_both_admin_levels(self):
        self.config = replace(
            self.config, web=replace(self.config.web, admin_session_max_duration_seconds=60)
        )
        app, client = self.make_web()
        app.auth.create_key()
        origin = {"Origin": str(client.base_url).rstrip("/")}
        for role, name in ((1, "owner"), (2, "helper")):
            app.auth.add_user(name, "test-password-123", role)
            with self.subTest(role=role), patch("rse.security.auth.time.time") as clock:
                start = 2000000000
                clock.return_value = start
                response = client.post(
                    "/api/admin/login",
                    json={"username": name, "password": "test-password-123"},
                    headers=origin,
                )
                self.assertEqual(response.status_code, 200, response.text)
                self.assertIn("Max-Age=60", response.headers["set-cookie"])
                token = response.cookies["rse_session"]
                # Explicit Cookie prevents browser expiry from hiding a server-side bug.
                headers = {
                    **origin,
                    "Cookie": "rse_session=" + token,
                    "X-CSRF-Token": response.json()["csrf_token"],
                }
                for offset in (0, 30, 59):
                    clock.return_value = start + offset
                    self.assertEqual(client.get("/api/admin/me", headers=headers).status_code, 200)
                    self.assertEqual(app.auth.session(token)["expires_at"], start + 60)
                for offset in (60, 61):
                    clock.return_value = start + offset
                    for path in ("me", "sources", "users"):
                        self.assertEqual(
                            client.get("/api/admin/" + path, headers=headers).status_code, 401
                        )
                    self.assertEqual(
                        client.post("/api/admin/logout", json={}, headers=headers).status_code, 401
                    )
                    self.assertIsNone(app.auth.session(token))
                response = client.post(
                    "/api/admin/login",
                    json={"username": name, "password": "test-password-123"},
                    headers=origin,
                )
                self.assertEqual(response.status_code, 200)
                self.assertIsNotNone(app.auth.session(response.cookies["rse_session"]))

    def test_admin_roles_reset_delete_password_and_rate_limit(self):
        app, client = self.make_web()
        app.auth.create_key()
        app.auth.add_user("owner", "owner-password-123", 1)
        app.auth.add_user("helper", "helper-password-123", 2)
        origin = {"Origin": str(client.base_url).rstrip("/")}

        def login(name, password):
            response = client.post(
                "/api/admin/login", json={"username": name, "password": password}, headers=origin
            )
            self.assertEqual(response.status_code, 200, response.text)
            return {**origin, "X-CSRF-Token": response.json()["csrf_token"]}

        headers = login("helper", "helper-password-123")
        self.assertEqual(client.get("/api/admin/sources").status_code, 200)
        self.assertEqual(client.get("/api/admin/users").status_code, 403)
        for path in ["users", "users/reset", "users/delete"]:
            self.assertEqual(
                client.post("/api/admin/" + path, json={}, headers=headers).status_code, 403
            )
        self.assertEqual(
            client.post(
                "/api/admin/logout", json={}, headers={**headers, "Origin": "http://evil.invalid"}
            ).status_code,
            403,
        )
        headers = login("owner", "owner-password-123")
        self.assertEqual(
            client.post(
                "/api/admin/users/reset",
                json={"username": "helper", "new_password": "replacement-password-123"},
                headers=headers,
            ).status_code,
            200,
        )
        self.assertIsNotNone(app.auth.authenticate("helper", "replacement-password-123"))
        self.assertEqual(
            client.post(
                "/api/admin/users/delete", json={"username": "helper"}, headers=headers
            ).status_code,
            200,
        )
        self.assertEqual(client.get("/api/admin/users").json()["users"], [])
        self.assertEqual(
            client.post(
                "/api/admin/password",
                json={
                    "current_password": "owner-password-123",
                    "new_password": "changed-password-123",
                },
                headers=headers,
            ).status_code,
            200,
        )
        self.assertEqual(client.get("/api/admin/me").status_code, 401)
        for _ in range(5):
            self.assertEqual(
                client.post(
                    "/api/admin/login",
                    json={"username": "owner", "password": "bad"},
                    headers=origin,
                ).status_code,
                401,
            )
        self.assertEqual(
            client.post(
                "/api/admin/login", json={"username": "owner", "password": "bad"}, headers=origin
            ).status_code,
            429,
        )

    def test_uvicorn_real_http_and_nonblocking_search(self):
        import http.client
        import socket

        app, _ = self.make_web()
        entered, release = threading.Event(), threading.Event()

        def slow_search(query):
            entered.set()
            if not release.wait(5):
                raise RuntimeError("Test did not release inference")
            return {
                "query": query,
                "sources": [],
                "time_scope": {"start": 0, "end": 0, "selected_ages": [0]},
                "reference_time": "2026-10-18T00:00:00+00:00",
            }

        app.search_service.search = slow_search
        server = app.make_server()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen(128)
            port = sock.getsockname()[1]
            worker = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
            worker.start()
            try:
                deadline = time.monotonic() + 5
                while not server.started and time.monotonic() < deadline:
                    threading.Event().wait(0.01)
                self.assertTrue(server.started)
                result = []

                def search_request():
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=8)
                    try:
                        conn.request(
                            "POST",
                            "/api/search",
                            json.dumps({"query": "slow"}),
                            {"Content-Type": "application/json"},
                        )
                        response = conn.getresponse()
                        result.append(response.status)
                        response.read()
                    finally:
                        conn.close()

                search_worker = threading.Thread(target=search_request)
                search_worker.start()
                self.assertTrue(entered.wait(3))
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                try:
                    conn.request("GET", "/static/app.js")
                    response = conn.getresponse()
                    self.assertEqual(response.status, 200)
                    response.read()
                    # Actual socket port must also be accepted by the origin check.
                    conn.request(
                        "POST", "/api/admin/login", "{}", {"Origin": f"http://127.0.0.1:{port}"}
                    )
                    response = conn.getresponse()
                    self.assertEqual(response.status, 400)
                    response.read()
                finally:
                    conn.close()
                release.set()
                search_worker.join(5)
                self.assertEqual(result, [200])
            finally:
                release.set()
                server.should_exit = True
                worker.join(8)
            self.assertFalse(worker.is_alive())


class CaptureLifecycleTests(LocalTest):
    def test_injected_detector_full_capture_lifecycle(self):
        from rse.capture.application import CaptureApplication
        from rse.capture.cli import build_parser
        from rse.capture.control import PauseController

        args = build_parser(self.config).parse_args(
            ["--no-youtube", "--no-weather", "--lta-limit", "1"]
        )
        args.fast_capture = False  # Exercise normal capture; fast-fill has separate tests.
        controller = PauseController()

        class Detector:
            def detect(self, frame):
                controller.close()
                return {"person": 1}, [], {"rain": "$Any$No"}, None

        class Lta:
            def run(self, frames, locations, stop, limit, interval, active, locations_db):
                deadline = time.monotonic() + 3
                while not active["snapshot"]["source_ids"] and time.monotonic() < deadline:
                    if stop.wait(0.01):
                        return
                source = next(iter(active["snapshot"]["source_ids"]))
                frames.put(Frame(source, "lta", datetime.now(timezone.utc).isoformat(), b"jpeg"))

        app = CaptureApplication(args, detector=Detector(), controller=controller)
        app.lta = Lta()
        timer = threading.Timer(4, controller.close)
        timer.start()
        self.addCleanup(timer.cancel)
        with patch("rse.capture.application.ConsolePauseKey.start"):
            app.run()
        with contextlib.closing(open_database(self.config.paths.samples)) as conn:
            self.assertEqual(conn.execute("select count(*) from samples").fetchone()[0], 1)
        self.assertTrue(controller.closed)
        self.assertEqual(len(self.config.paths.admin_key.read_bytes()), 32)

    def test_pause_waits_for_inflight_unit_then_resumes(self):
        from rse.capture.control import PauseController

        controller = PauseController()
        entered = threading.Event()
        finished = threading.Event()
        with controller.unit():
            controller.toggle()
            self.assertEqual(controller.active, 1)

            def attempt():
                entered.set()
                with controller.unit() as admitted:
                    if admitted:
                        finished.set()

            worker = threading.Thread(target=attempt)
            worker.start()
            self.assertTrue(entered.wait(1))
            self.assertFalse(finished.wait(0.02))
        controller.toggle()
        self.assertTrue(finished.wait(1))
        worker.join(1)
        controller.close()


class SceneTests(LocalTest):
    def test_scene_selection_current_schema_and_cache(self):
        import hashlib

        import numpy as np

        from rse.scoring.scene import choose_scene_labels

        class Embedder:
            def get_sentence_embedding_dimension(self):
                return 32

            def encode(self, texts, **kwargs):
                single = isinstance(texts, str)
                texts = [texts] if single else texts
                values = (
                    np.array(
                        [list(hashlib.sha256(t.encode()).digest()) for t in texts], dtype=np.float32
                    )
                    + 1
                )
                values /= np.linalg.norm(values, axis=1, keepdims=True)
                return values[0] if single else values

        response = {
            "parts": [
                {
                    "text": "a park",
                    "kind": "inferred",
                    "alternatives": [
                        {"features": [{"object": "tree", "quantity": {"mode": "more"}}]}
                    ],
                }
            ]
        }
        options = dict(
            query="a park",
            k=3,
            quantity_file=FIXTURES / "quantities.jsonl",
            labels_path=str(FIXTURES / "labels.json"),
            relations_path=FIXTURES / "relations.jsonl",
            generator=lambda _: json.dumps(response),
            embedding_model=Embedder(),
            cache_path=self.root / "embeddings.npz",
            deterministic=True,
        )
        first = choose_scene_labels(**options)
        self.assertEqual(first["query"], "a park")
        self.assertEqual(first["number_of_yoloe_labels"], 9)
        self.assertTrue(first["selected"])
        self.assertIn("tree", [item["label"] for item in first["selected"]])
        self.assertTrue(all(item["object_hint"] == "tree" for item in first["inferred_features"]))
        self.assertTrue((self.root / "embeddings.npz").is_file())
        self.assertEqual(choose_scene_labels(**options), first)


if __name__ == "__main__":
    unittest.main()
