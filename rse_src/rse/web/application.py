"""Composition root: build application objects without I/O or loading ML models."""

from __future__ import annotations

import threading
import time

import uvicorn

from rse.config import AppConfig
from rse.ranking.repository import CameraReadRepository
from rse.ranking.service import RankingService
from rse.security.auth import AuthStore
from rse.temporal.predictor import TemporalPredictor

from .enrichment import LocationEnricher
from .geocoding import GeocodingService
from .handler import create_api
from .search import SearchService
from .sources import SourceAdminService
from .tokens import OneMapTokenProvider


class LoginRateLimiter:
    def __init__(self, clock=time.time):
        self._attempts = {}
        self._lock = threading.Lock()
        self._clock = clock

    def blocked(self, identity):
        with self._lock:
            count, until = self._attempts.get(identity, (0, 0))
            if until < self._clock():
                self._attempts.pop(identity, None)
                return False
            return count >= 5

    def failed(self, identity):
        with self._lock:
            now = self._clock()
            self._attempts = {
                key: value for key, value in self._attempts.items() if value[1] >= now
            }
            count, until = self._attempts.get(identity, (0, 0))
            self._attempts[identity] = (count + 1, now + 60)

    def clear(self, identity):
        with self._lock:
            self._attempts.pop(identity, None)


class WebApplication:
    def __init__(self, config: AppConfig, *, ranking=None, geocoder=None):
        self.config = config
        p = config.paths
        self.auth = AuthStore(
            p.admins,
            p.admin_key,
            session_seconds=config.web.admin_session_max_duration_seconds,
        )
        self.login_limiter = LoginRateLimiter()
        self._owns_geocoder = geocoder is None
        self.geocoder = geocoder or GeocodingService(
            OneMapTokenProvider(
                p.onemap_token,
                credentials_file=p.onemap_credentials,
                ca_bundle=config.web.onemap_ca_bundle,
            ),
            ca_bundle=config.web.onemap_ca_bundle,
            debug=config.web.geocode_debug,
            cache_size=config.web.geocode_cache_size,
            cache_ttl=config.web.geocode_cache_ttl_seconds,
        )
        self.sources = SourceAdminService(p, self.auth, self.geocoder)
        if ranking is None:
            from rse.scoring.service import ScoringService

            ranking = RankingService(
                CameraReadRepository(p.samples, p.locations, p.admin_key),
                TemporalPredictor(p.temporal_model, config.search.force_temporal_cpu),
                ScoringService(config),
            )
        self.enricher = LocationEnricher(p, self.sources, self.geocoder, config.web.geocode_debug)
        self.search_service = SearchService(
            ranking, self.enricher, p, config.web.max_images_per_source
        )

    def close(self):
        if self._owns_geocoder:
            self.geocoder.close()

    def auth_store(self):
        return self.sources.auth_store()

    def make_app(self):
        """Build the ASGI API around this instance's existing services."""
        return create_api(self)

    def make_server(self):
        # One process: models, search lock and login limiter are process-local.
        return uvicorn.Server(
            uvicorn.Config(
                self.make_app(),
                host=self.config.web.host,
                port=self.config.web.port,
                workers=1,
                proxy_headers=False,
                log_config=None,
            )
        )
