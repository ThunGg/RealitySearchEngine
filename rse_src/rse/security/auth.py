"""Local admin accounts and sessions. Requires: pip install cryptography.

Passwords are salted scrypt hashes (not reversibly encrypted). Account records
and session records are sealed with AES-256-GCM. Keep the generated 32-byte key
file separate from database backups; losing it makes accounts unrecoverable.
"""

from __future__ import annotations

import base64
import hmac
import os
import re
import secrets
import time
from contextlib import closing
from pathlib import Path

from sqlalchemy.exc import IntegrityError

from rse.config import WebSettings
from rse.db import DatabaseConnection, connect_database

from .crypto import KeyStore, PasswordHasher, RecordCipher

USERNAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{3,40}$")
SCRYPT_N, SCRYPT_R, SCRYPT_P = 1 << 17, 8, 1
SESSION_SECONDS = WebSettings().admin_session_max_duration_seconds


class AuthError(ValueError):
    pass


class AuthStore:
    def __init__(
        self,
        database: str | Path,
        key_file: str | Path,
        *,
        session_seconds: int = SESSION_SECONDS,
    ):
        if type(session_seconds) is not int or session_seconds <= 0:
            raise ValueError("session_seconds must be a positive integer")
        self.session_seconds = session_seconds
        self.database = Path(database).expanduser().resolve()
        self.key_file = Path(key_file).expanduser().resolve()
        self._keys = KeyStore(self.key_file)
        self._cipher = RecordCipher(self._keys)

    def create_key(self) -> None:
        self._keys.create()

    def key(self) -> bytes:
        try:
            return self._keys.read()
        except ValueError as exc:
            raise AuthError(str(exc)) from exc

    def connect(self) -> DatabaseConnection:
        return connect_database(self.database, "admins")

    def _index(self, label: str, value: str) -> bytes:
        return self._cipher.index(label, value)

    def _seal(self, data: dict, aad: bytes) -> bytes:
        return self._cipher.seal(data, aad)

    def _open(self, sealed: bytes, aad: bytes) -> dict:
        try:
            return self._cipher.open(sealed, aad)
        except ValueError as exc:
            raise AuthError(str(exc)) from exc

    def seal_location(self, source_id: str, location: dict) -> bytes:
        return self._seal(location, b"location:" + source_id.encode())

    def open_location(self, source_id: str, sealed: bytes) -> dict:
        return self._open(sealed, b"location:" + source_id.encode())

    @staticmethod
    def validate_user(username: str, password: str) -> str:
        if not isinstance(username, str) or not isinstance(password, str):
            raise AuthError("Username and password are required")
        username = username.strip().lower()
        if not USERNAME_RE.fullmatch(username):
            raise AuthError("Username must have 3–40 letters, digits, _, . or -")
        if not 12 <= len(password) <= 256:
            raise AuthError("Password must have 12–256 characters")
        return username

    @staticmethod
    def password_hash(password: str, salt: bytes) -> bytes:
        return PasswordHasher.hash(password, salt)

    def user_count(self) -> int:
        with closing(self.connect()) as conn:
            return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]

    def add_user(self, username: str, password: str, role: int) -> None:
        username = self.validate_user(username, password)
        if role not in (1, 2):
            raise AuthError("Invalid admin role")
        index = self._index("user", username)
        salt = os.urandom(16)
        record = {
            "username": username,
            "role": role,
            "salt": base64.b64encode(salt).decode(),
            "password_hash": base64.b64encode(self.password_hash(password, salt)).decode(),
        }
        with closing(self.connect()) as conn:
            try:
                with conn:
                    conn.execute(
                        "INSERT INTO users VALUES (?, ?)",
                        (index, self._seal(record, b"user:" + index)),
                    )
            except IntegrityError as exc:
                raise AuthError("Username already exists") from exc

    def list_level2_users(self) -> list[dict]:
        """Expose account names and roles, never password hashes or salts."""
        with closing(self.connect()) as conn:
            rows = conn.execute("SELECT username_index, sealed_record FROM users").fetchall()
        users = [self._open(sealed, b"user:" + index) for index, sealed in rows]
        return sorted(
            ({"username": row["username"], "role": 2} for row in users if row["role"] == 2),
            key=lambda row: row["username"],
        )

    def _existing_user(self, conn: DatabaseConnection, username: str) -> tuple[bytes, dict]:
        if not isinstance(username, str):
            raise AuthError("Invalid username")
        username = username.strip().lower()
        if not USERNAME_RE.fullmatch(username):
            raise AuthError("Invalid username")
        index = self._index("user", username)
        row = conn.execute(
            "SELECT sealed_record FROM users WHERE username_index=?", (index,)
        ).fetchone()
        if row is None:
            raise AuthError("Account not found")
        record = self._open(row[0], b"user:" + index)
        if record["username"] != username:
            raise AuthError("Invalid account record")
        return index, record

    def _revoke_user_sessions(self, conn: DatabaseConnection, username: str) -> None:
        for index, sealed in conn.execute("SELECT token_index, sealed_record FROM sessions"):
            record = self._open(sealed, b"session:" + index)
            if record.get("username") == username:
                conn.execute("DELETE FROM sessions WHERE token_index=?", (index,))

    def _replace_password(
        self, conn: DatabaseConnection, index: bytes, record: dict, password: str
    ) -> None:
        salt = os.urandom(16)
        record["salt"] = base64.b64encode(salt).decode()
        record["password_hash"] = base64.b64encode(self.password_hash(password, salt)).decode()
        conn.execute(
            "UPDATE users SET sealed_record=? WHERE username_index=?",
            (self._seal(record, b"user:" + index), index),
        )
        self._revoke_user_sessions(conn, record["username"])

    def reset_level2_password(self, username: str, new_password: str) -> None:
        self.validate_user(username, new_password)
        with closing(self.connect()) as conn:
            with conn:
                index, record = self._existing_user(conn, username)
                if record["role"] != 2:
                    raise AuthError("Only level 2 passwords can be reset here")
                self._replace_password(conn, index, record, new_password)

    def change_own_password(self, username: str, current_password: str, new_password: str) -> None:
        if not isinstance(current_password, str):
            raise AuthError("Current password is required")
        self.validate_user(username, new_password)
        with closing(self.connect()) as conn:
            with conn:
                index, record = self._existing_user(conn, username)
                expected = base64.b64decode(record["password_hash"])
                actual = self.password_hash(current_password, base64.b64decode(record["salt"]))
                if not hmac.compare_digest(expected, actual):
                    raise AuthError("Current password is incorrect")
                if hmac.compare_digest(current_password, new_password):
                    raise AuthError("New password must differ from current password")
                self._replace_password(conn, index, record, new_password)

    def delete_level2_user(self, username: str) -> None:
        with closing(self.connect()) as conn:
            with conn:
                index, record = self._existing_user(conn, username)
                if record["role"] != 2:
                    raise AuthError("Only level 2 accounts can be deleted")
                conn.execute("DELETE FROM users WHERE username_index=?", (index,))
                self._revoke_user_sessions(conn, record["username"])

    def authenticate(self, username: str, password: str) -> dict | None:
        if not isinstance(username, str) or not isinstance(password, str):
            return None
        username = username.strip().lower()
        if not USERNAME_RE.fullmatch(username) or len(password) > 256:
            return None
        index = self._index("user", username)
        with closing(self.connect()) as conn:
            row = conn.execute(
                "SELECT sealed_record FROM users WHERE username_index=?", (index,)
            ).fetchone()
        if row is None:
            return None
        record = self._open(row[0], b"user:" + index)
        actual = self.password_hash(password, base64.b64decode(record["salt"]))
        return (
            {"username": username, "role": record["role"]}
            if hmac.compare_digest(actual, base64.b64decode(record["password_hash"]))
            else None
        )

    def issue_session(self, user: dict) -> tuple[str, str]:
        token = secrets.token_urlsafe(32)
        csrf = secrets.token_urlsafe(32)
        index = self._index("session", token)
        expires = int(time.time()) + self.session_seconds
        record = {**user, "csrf": csrf, "expires_at": expires}
        with closing(self.connect()) as conn:
            with conn:
                conn.execute(
                    "INSERT INTO sessions VALUES (?, ?, ?)",
                    (index, self._seal(record, b"session:" + index), expires),
                )
        return token, csrf

    def session(self, token: str | None) -> dict | None:
        if not token or len(token) > 128:
            return None
        index = self._index("session", token)
        with closing(self.connect()) as conn:
            row = conn.execute(
                "SELECT sealed_record, expires_at FROM sessions WHERE token_index=?",
                (index,),
            ).fetchone()
        if not row or row[1] <= time.time():
            return None
        record = self._open(row[0], b"session:" + index)
        return record if record["expires_at"] == row[1] else None

    def revoke_session(self, token: str) -> None:
        with closing(self.connect()) as conn:
            with conn:
                conn.execute(
                    "DELETE FROM sessions WHERE token_index=?",
                    (self._index("session", token),),
                )
