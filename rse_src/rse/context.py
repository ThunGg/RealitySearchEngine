"""Reusable notebook/API context; keeps one predictor/scorer pair per application."""

from __future__ import annotations

from rse.config import AppConfig
from rse.ranking.repository import CameraReadRepository
from rse.ranking.service import RankingService
from rse.temporal.predictor import TemporalPredictor


class ApplicationContext:
    def __init__(self, config=None):
        from rse.scoring.service import ScoringService

        self.config = config or AppConfig.load()
        p = self.config.paths
        self.scorer = ScoringService(self.config)
        self.predictor = TemporalPredictor(p.temporal_model, self.config.search.force_temporal_cpu)
        self.ranking = RankingService(
            CameraReadRepository(p.samples, p.locations, p.admin_key), self.predictor, self.scorer
        )

    def rank_query(self, query, *, reference_time=None):
        return self.ranking.rank(query, reference_time=reference_time)
