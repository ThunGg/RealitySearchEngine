"""Lazy, reusable HTTPX connection pools with explicit ownership and verified TLS."""

from __future__ import annotations

import ssl
import threading

import certifi
import httpx


class HttpPool:
    def __init__(self, ca_bundle=None):
        self.ca_bundle = ca_bundle
        self._client = None
        self._lock = threading.Lock()

    @property
    def client(self):
        with self._lock:
            if self._client is None:
                context = ssl.create_default_context(cafile=self.ca_bundle or certifi.where())
                self._client = httpx.Client(
                    verify=context,
                    timeout=httpx.Timeout(8, connect=3, pool=3),
                    limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
                    follow_redirects=False,
                )
            return self._client

    def close(self):
        with self._lock:
            if self._client is not None:
                self._client.close()
                self._client = None
