from __future__ import annotations

import logging
import math
import re
import threading

import httpx
from cachetools import TTLCache

from rse.http import HttpPool

from .tokens import OneMapTokenError

LOG = logging.getLogger("rse.web")


class GeocodingService:
    def __init__(
        self,
        token_provider,
        ca_bundle=None,
        debug=False,
        *,
        cache_size=2048,
        cache_ttl=86400,
        http_client=None,
        timer=None,
    ):
        self.token_provider = token_provider
        self.ca_bundle, self.debug = ca_bundle, debug
        self._cache = TTLCache(
            maxsize=cache_size, ttl=cache_ttl, **({"timer": timer} if timer else {})
        )
        self._lock = threading.RLock()
        self._pool = HttpPool(ca_bundle)
        self._http_client = http_client

    @property
    def http_client(self):
        return self._http_client if self._http_client is not None else self._pool.client

    def close(self):
        self._pool.close()
        self.token_provider.close()

    def onemap_get(self, endpoint: str, parameters: dict) -> dict:
        token = self.token_provider.get()
        if token is None:
            return {}
        url = "https://www.onemap.gov.sg" + endpoint
        response = self.http_client.get(
            url, params=parameters, headers={"Authorization": token}, timeout=3
        )
        if response.status_code == 401:
            token = self.token_provider.get(force_refresh=True)
            if token:
                response = self.http_client.get(
                    url, params=parameters, headers={"Authorization": token}, timeout=3
                )
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("OneMap returned a non-object JSON response")
        if data.get("error"):
            raise ValueError("OneMap API reported an error")
        if self.debug:
            LOG.info("OneMap %s: response keys=%s", endpoint, list(data))
        return data

    def postal_coordinates(self, postal: str) -> tuple[float, float] | None:
        key = ("postal", postal)
        with self._lock:
            if key in self._cache:
                if self.debug:
                    LOG.info("Postal %s: cached coordinates %s", postal, self._cache[key])
                return self._cache[key]
        try:
            data = self.onemap_get(
                "/api/common/elastic/search",
                {
                    "searchVal": postal,
                    "returnGeom": "Y",
                    "getAddrDetails": "Y",
                    "pageNum": 1,
                },
            )
            rows = data.get("results") or []
            match = next(
                (row for row in rows if str(row.get("POSTAL", "")).zfill(6) == postal),
                None,
            )
            value = (float(match["LATITUDE"]), float(match["LONGITUDE"])) if match else None
        except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError, OneMapTokenError) as exc:
            LOG.warning("OneMap postal lookup failed for %s: %s", postal, exc)
            return None
        if self.debug:
            LOG.info(
                "Postal %s: %s (%d OneMap results)",
                postal,
                f"coordinates={value}" if value else "no exact postal match",
                len(rows),
            )
        if value is not None:
            with self._lock:
                self._cache[key] = value
        return value

    def coordinates_postal(self, latitude: float, longitude: float) -> str | None:
        key = ("coords", round(latitude, 6), round(longitude, 6))
        with self._lock:
            if key in self._cache:
                if self.debug:
                    LOG.info(
                        "Coordinates %s,%s: cached postal %s",
                        latitude,
                        longitude,
                        self._cache[key],
                    )
                return self._cache[key]
        try:
            data = self.onemap_get(
                "/api/public/revgeocode",
                {
                    "location": f"{latitude},{longitude}",
                    "buffer": 40,
                    "addressType": "All",
                },
            )
            rows = data.get("GeocodeInfo") or []
            candidates = []
            for row in rows:
                code = str(row.get("POSTALCODE", ""))
                if re.fullmatch("[0-9]{6}", code):
                    lat, lon = (float(row["LATITUDE"]), float(row["LONGITUDE"]))
                    distance = math.hypot(
                        (lat - latitude) * 111000,
                        (lon - longitude) * 111000 * math.cos(math.radians(latitude)),
                    )
                    if distance <= 40:
                        candidates.append((distance, code))
            value = min(candidates)[1] if candidates else None
        except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError, OneMapTokenError) as exc:
            LOG.warning("OneMap reverse lookup failed for %s,%s: %s", latitude, longitude, exc)
            return None
        if self.debug:
            LOG.info(
                "Coordinates %s,%s: %s (%d nearby addresses, %d with postal within 40 m)",
                latitude,
                longitude,
                f"postal={value}" if value else "no matching postal",
                len(rows),
                len(candidates),
            )
        if value is not None:
            with self._lock:
                self._cache[key] = value
        return value
