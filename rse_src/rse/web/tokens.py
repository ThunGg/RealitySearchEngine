"""Project-local OneMap credentials and token lifecycle.

Adapted from the supplied onemap_token_manager.py: plain AT.txt, matching
expiry sidecar/JWT fallback, early renewal, atomic writes and verified TLS.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from rse.http import HttpPool

LOG = logging.getLogger("rse.onemap")


class OneMapTokenError(RuntimeError):
    """Cannot obtain or persist a usable token. Messages never include secrets."""


@dataclass(frozen=True)
class OneMapCredentials:
    email: str
    password: str = field(repr=False)


class CredentialsFile:
    def __init__(self, path: Path):
        self.path = Path(path)

    def read(self) -> OneMapCredentials | None:
        try:
            lines = self.path.read_text(encoding="utf-8-sig").splitlines()
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise OneMapTokenError("Cannot read OneMap credentials file.") from exc
        values = {}
        for line in lines:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            key, separator, value = line.partition("=")
            key = key.strip().lower()
            if key == "username":
                key = "email"
            if not separator or key not in {"email", "password"} or key in values:
                raise OneMapTokenError(
                    "Credentials file must contain email= and password= once each."
                )
            values[key] = value.strip() if key == "email" else value
        if not any(values.values()):
            return None
        if not values.get("email") or not values.get("password"):
            raise OneMapTokenError("Fill both email and password in OneMap credentials file.")
        return OneMapCredentials(values["email"], values["password"])


class TokenFileStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.metadata_path = Path(str(path) + ".meta.json")

    @staticmethod
    def jwt_expiry(token: str) -> float:
        # Only a scheduling hint; OneMap validates the actual JWT signature.
        try:
            part = token.split(".")[1]
            payload = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
            return float(payload["exp"])
        except (ValueError, TypeError, KeyError, IndexError, UnicodeError):
            return 0.0

    def read(self) -> tuple[str, float]:
        try:
            raw = self.path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return "", 0.0
        except OSError as exc:
            raise OneMapTokenError("Cannot read the token file.") from exc
        if not raw:
            return "", 0.0
        # Read the earlier refactor's JSON once; normalize to plain AT.txt on reuse.
        if raw.startswith("{"):
            try:
                record = json.loads(raw)
                return record["access_token"], float(record["expiry_timestamp"])
            except (ValueError, TypeError, KeyError):
                return "", 0.0
        token = raw.removeprefix("Bearer ").strip()
        try:
            metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            if metadata.get("access_token") == token:
                return token, float(metadata["expiry_timestamp"])
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            pass
        return token, self.jwt_expiry(token)

    @staticmethod
    def atomic_write(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def write(self, token: str, expiry: float) -> None:
        try:
            self.atomic_write(self.path, token + "\n")
            self.atomic_write(
                self.metadata_path,
                json.dumps(
                    {
                        "access_token": token,
                        "expiry_timestamp": expiry,
                    },
                    indent=2,
                )
                + "\n",
            )
        except OSError as exc:
            raise OneMapTokenError("Cannot save OneMap token files.") from exc


class OneMapTokenProvider:
    def __init__(
        self,
        path: Path,
        *,
        credentials_file: Path | None = None,
        ca_bundle=None,
        http_client=None,
        clock=time.time,
        refresh_before_seconds=300.0,
        timeout=20.0,
    ):
        if not math.isfinite(refresh_before_seconds) or refresh_before_seconds < 0:
            raise ValueError("refresh_before_seconds must be finite and >= 0")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and > 0")
        self.path = Path(path)
        self.store = TokenFileStore(self.path)
        self.credentials = CredentialsFile(
            credentials_file or self.path.with_name("onemap_credentials.txt")
        )
        self._pool = HttpPool(ca_bundle)
        self._http_client, self.clock = http_client, clock
        self.refresh_before_seconds, self.timeout = refresh_before_seconds, timeout
        self._lock = threading.RLock()

    def available(self) -> bool:
        return self.path.is_file() or self.credentials.path.is_file()

    @property
    def http_client(self):
        return self._http_client if self._http_client is not None else self._pool.client

    def close(self):
        self._pool.close()  # Injected clients belong to their caller.

    def get(self, force_refresh=False) -> str | None:
        with self._lock:
            token, expiry = self.store.read()
            if (
                not force_refresh
                and token
                and math.isfinite(expiry)
                and expiry > self.clock() + self.refresh_before_seconds
            ):
                token = self._validate(token)
                if self.path.read_text(encoding="utf-8").lstrip().startswith("{"):
                    self.store.write(token, expiry)
                return token
            credentials = self.credentials.read()
            if credentials is None:
                if token:
                    raise OneMapTokenError(
                        "Token needs renewal; fill config/onemap_credentials.txt."
                    )
                return None
            try:
                response = self.http_client.post(
                    "https://www.onemap.gov.sg/api/auth/post/getToken",
                    json={"email": credentials.email, "password": credentials.password},
                    headers={"Accept": "application/json"},
                    timeout=self.timeout,
                )
                response.raise_for_status()
                data = response.json()
            except httpx.HTTPStatusError as exc:
                raise OneMapTokenError(
                    f"OneMap authentication failed (HTTP {exc.response.status_code})."
                ) from None
            except httpx.RequestError:
                raise OneMapTokenError(
                    "Cannot connect securely to OneMap; check network and CA certificates."
                ) from None
            except (ValueError, UnicodeError):
                raise OneMapTokenError("OneMap returned invalid JSON.") from None
            try:
                token = self._validate(data["access_token"])
                expiry = float(data["expiry_timestamp"])
                if (
                    not math.isfinite(expiry)
                    or expiry <= self.clock() + self.refresh_before_seconds
                ):
                    raise ValueError("Invalid expiry")
            except (ValueError, KeyError, TypeError) as exc:
                raise OneMapTokenError("OneMap did not return a usable token and expiry.") from exc
            self.store.write(token, expiry)
            LOG.info("OneMap token renewed; expiry_timestamp=%s", int(expiry))
            return token

    @staticmethod
    def _validate(token):
        if not isinstance(token, str) or not token or any(c.isspace() for c in token):
            raise ValueError("Invalid OneMap access token")
        return token
