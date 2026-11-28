"""Key lifecycle and authenticated record encryption, independent of SQL."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM


class KeyStore:
    def __init__(self, path: Path):
        self.path = Path(path).expanduser().resolve()

    def create(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(AESGCM.generate_key(bit_length=256))
        except BaseException:
            self.path.unlink(missing_ok=True)
            raise

    def read(self):
        key = self.path.read_bytes()
        if len(key) != 32:
            raise ValueError("AES-256 key must contain exactly 32 bytes")
        return key


class RecordCipher:
    def __init__(self, keys: KeyStore):
        self.keys = keys

    def index(self, label, value):
        return hmac.new(self.keys.read(), (label + ":" + value).encode(), hashlib.sha256).digest()

    def seal(self, data, aad):
        nonce = os.urandom(12)
        value = json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode()
        return nonce + AESGCM(self.keys.read()).encrypt(nonce, value, aad)

    def open(self, sealed, aad):
        if len(sealed) < 29:
            raise ValueError("Corrupted encrypted record")
        return json.loads(AESGCM(self.keys.read()).decrypt(sealed[:12], sealed[12:], aad))


class PasswordHasher:
    @staticmethod
    def hash(password, salt):
        return hashlib.scrypt(
            password.encode(),
            salt=salt,
            n=1 << 17,
            r=8,
            p=1,
            dklen=32,
            maxmem=256 * 1024 * 1024,
        )
