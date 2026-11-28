"""Offline tests for token lifecycle and project path containment."""

import base64
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from rse.config import AppConfig
from rse.runtime import configure_environment, local_path
from rse.web.tokens import CredentialsFile, OneMapTokenError, OneMapTokenProvider, TokenFileStore


class OneMapTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.token = self.root / "AT.txt"
        self.credentials = self.root / "onemap_credentials.txt"
        self.credentials.write_text("email=test@example.invalid\npassword= secret=#value \n")
        self.calls = []
        self.now = 1000

    def client(self, handler):
        client = httpx.Client(transport=httpx.MockTransport(handler))
        self.addCleanup(client.close)
        return client

    def provider(self):
        def respond(request):
            self.calls.append(json.loads(request.content))
            return httpx.Response(
                200, json={"access_token": "new-token", "expiry_timestamp": self.now + 5000}
            )

        return OneMapTokenProvider(
            self.token, http_client=self.client(respond), clock=lambda: self.now
        )

    def test_credentials_preserve_password_and_hide_repr(self):
        credentials = CredentialsFile(self.credentials).read()
        self.assertEqual(credentials.password, " secret=#value ")
        self.assertNotIn("secret", repr(credentials))

    def test_early_refresh_force_refresh_and_plain_storage(self):
        TokenFileStore(self.token).write("old-token", self.now + 299)
        provider = self.provider()
        self.assertEqual(provider.get(), "new-token")
        self.assertEqual(provider.get(), "new-token")
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.token.read_text(), "new-token\n")
        self.credentials.write_text("username=new@example.invalid\npassword=changed\n")
        provider.get(force_refresh=True)
        self.assertEqual(self.calls[-1]["email"], "new@example.invalid")
        self.assertEqual(len(self.calls), 2)
        if os.name == "posix":
            self.assertEqual(TokenFileStore(self.token).metadata_path.stat().st_mode & 0o777, 0o600)

    def test_jwt_fallback_ignores_mismatched_metadata(self):
        payload = (
            base64.urlsafe_b64encode(json.dumps({"exp": self.now + 5000}).encode())
            .decode()
            .rstrip("=")
        )
        token = "header." + payload + ".signature"
        self.token.write_text(token)
        TokenFileStore(self.token).metadata_path.write_text(
            json.dumps({"access_token": "another-token", "expiry_timestamp": 0})
        )
        self.assertEqual(self.provider().get(), token)
        self.assertEqual(self.calls, [])

    def test_unknown_expiry_requires_credentials(self):
        self.token.write_text("old-opaque-token")
        self.credentials.unlink()
        with self.assertRaises(OneMapTokenError):
            self.provider().get()

    def test_previous_json_format_migrated(self):
        self.token.write_text(
            json.dumps({"access_token": "old-token", "expiry_timestamp": self.now + 5000})
        )
        self.assertEqual(self.provider().get(), "old-token")
        self.assertEqual(self.token.read_text(), "old-token\n")
        self.assertEqual(self.calls, [])

    def test_server_error_does_not_expose_response(self):
        client = self.client(lambda request: httpx.Response(401, text="secret"))
        provider = OneMapTokenProvider(self.token, http_client=client)
        with self.assertRaises(OneMapTokenError) as caught:
            provider.get()
        self.assertNotIn("secret", str(caught.exception))
        self.assertFalse(self.token.exists())

    def test_bad_expiry_does_not_replace_existing_token(self):
        TokenFileStore(self.token).write("old", 1)
        provider = OneMapTokenProvider(
            self.token,
            http_client=self.client(
                lambda request: httpx.Response(
                    200, json={"access_token": "bad", "expiry_timestamp": "nan"}
                )
            ),
        )
        with self.assertRaises(OneMapTokenError):
            provider.get()
        self.assertEqual(self.token.read_text(), "old\n")

    def test_paths_and_cache_stay_inside_project(self):
        config = AppConfig.load(root=self.root)
        self.assertEqual(config.paths.admin_key, self.root / "config/rse_admin.key")
        for value in vars(config.paths).values():
            if isinstance(value, Path):
                self.assertTrue(value.is_relative_to(self.root))
        with self.assertRaises(ValueError):
            local_path("../outside", self.root)
        (self.root / "escape").symlink_to(self.root.parent, target_is_directory=True)
        with self.assertRaises(ValueError):
            local_path("escape/outside", self.root)
        import sys

        previous = sys.pycache_prefix
        try:
            with patch.dict(os.environ):
                values = configure_environment(self.root)
                self.assertTrue(all(Path(v).is_relative_to(self.root) for v in values.values()))
        finally:
            sys.pycache_prefix = previous
