from __future__ import annotations

from pathlib import Path
from threading import RLock
from typing import Any

from rse.config import QueryThresholds

from .common import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_QUANTITIES_PATH,
    DEFAULT_RELATIONS_PATH,
)
from .engine import QuantitySimilarityScorer


class ScoringService:
    def __init__(self, config):
        self.config = config
        self._engines = {}
        self._lock = RLock()

    def __call__(self, query, objects):
        options = self.config.search
        with self._lock:
            return self.score(
                query,
                objects,
                relations_path=self.config.paths.relations,
                quantities_path=self.config.paths.quantities,
                embedding_model=options.embedding_model,
                semantic_mapping=options.semantic_mapping,
                scene_k=options.scene_k,
                scene_seed=options.scene_seed,
                scene_temperature=options.scene_temperature,
                scene_deterministic=options.scene_deterministic,
                scene_fallback=options.scene_fallback,
                scene_cache_path=self.config.paths.scene_cache,
            )

    def _get_scorer(
        self,
        relations_path: str,
        quantities_path: str,
        embedding_model: str,
        use_semantic: bool,
    ) -> QuantitySimilarityScorer:
        key = (
            relations_path,
            quantities_path,
            embedding_model,
            use_semantic,
            self.config.search.qwen_on_unhandled_requirements,
        )
        if key not in self._engines:
            if len(self._engines) >= 4:
                self._engines.pop(next(iter(self._engines)))
            self._engines[key] = QuantitySimilarityScorer(
                Path(relations_path),
                Path(quantities_path),
                embedding_model,
                use_semantic,
                thresholds=self.config.search.thresholds,
                qwen_on_unhandled_requirements=self.config.search.qwen_on_unhandled_requirements,
            )
        return self._engines[key]

    def score(
        self,
        Q: str | dict[str, Any],
        D: dict[str, int | float | str],
        *,
        relations_path: str | Path = DEFAULT_RELATIONS_PATH,
        quantities_path: str | Path = DEFAULT_QUANTITIES_PATH,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        semantic_mapping: bool = True,
        object_match_threshold: float | None = None,
        extra_object_type_penalty: float = 0.5,
        extra_object_count_penalty: float = 0.15,
        quantity_score_strength: float = 0.5,
        quantity_log_tolerance: float = 1.0,
        quantity_modifier_match_threshold: float | None = None,
        object_expansion_threshold: float | None = None,
        max_expanded_objects: int | None = None,
        penalize_unmentioned_objects: bool = False,
        scene_fallback: bool = True,
        scene_verbose: bool = False,
        scene_k: int = 8,
        scene_seed: int = 42,
        scene_temperature: float = 0.12,
        scene_deterministic: bool = True,
        scene_cache_path: str | Path | None = "yoloe26_label_embeddings.npz",
        scene_checkpoint: str | None = None,
    ) -> dict[str, Any]:
        """Return quantity similarity, penalty and diagnostic details for ``Q`` vs ``D``.

        ``DNew`` is a JSON-compatible snapshot of Q's preprocessing and, when scene
        fallback runs, its Qwen-generated features and retrieved YOLOE label selection.
        Pass it as Q to skip both the query extraction and the expensive Qwen/scene
        selector on later calls; only the comparison against the new D runs again.
        A changed selector configuration or underlying resource regenerates its cache.

        ``similarity_score`` is the confidence-weighted quantity agreement [0, 1].
        ``"$Any$Yes"`` means that a semantic object is present and ``"$Any$No"``
        means it is absent; either accepts any numeric quantity when noun concept and
        polarity match Q. Thus ``{"rain": "$Any$Yes"}`` matches "heavy rain", while
        ``{"rain": "$Any$No"}`` matches "no rain". Bare ``"$Any$"`` plus a negative
        key remains supported for backward compatibility.
        ``query_elements`` contains per-object/per-factor satisfaction percentages;
        unevaluable factors use ``satisfaction_percent=None`` rather than inventing
        evidence that is absent from the detector dictionary.
        ``penalty_score`` grows only with surplus objects present in D but absent from Q [0, 1]
        when ``penalize_unmentioned_objects=True``. It is zero by default because a
        search query is a partial, not exhaustive, scene description.
        ``score_A`` is derived only from quantity similarity and is a signed additive correction in
        [-quantity_score_strength, +quantity_score_strength]. With the default
        strength 0.5, A has the same span as model B's predicted_score [0, 1].
        ``penalty_score`` is intentionally separate and never changes ``score_A``.
        Larger ``quantity_log_tolerance`` makes score_A more forgiving of quantity errors.
        When constraints are absent, unmapped, or leave unhandled requirements, scene_fallback uses Qwen
        generation and label retrieval; qwen_inferred_objects reports the resulting
        YOLOE labels. A successful Qwen result always owns similarity_score; failures raise.
        scene_verbose=True also prints them. Inferred scene scores
        do not contribute to score_A, which represents explicit quantity evidence.
        scene_k limits only the displayed selection. Each Qwen feature retains
        its own evidence pool for scoring, and deterministic display selection is
        the default. scene_checkpoint validates labels against
        the real checkpoint when supplied; otherwise relation-file IDs are used.

        Example:
            Q = "exactly one bus and at least two people"
            D = {"bus": 1, "person": 3}
            result = score_quantity_similarity(Q, D)
        """
        thresholds = self.config.search.thresholds
        object_match_threshold = (
            thresholds.object_match if object_match_threshold is None else object_match_threshold
        )
        quantity_modifier_match_threshold = (
            thresholds.quantity_modifier_match
            if quantity_modifier_match_threshold is None
            else quantity_modifier_match_threshold
        )
        object_expansion_threshold = (
            thresholds.object_expansion
            if object_expansion_threshold is None
            else object_expansion_threshold
        )
        QueryThresholds(
            object_match=object_match_threshold,
            quantity_modifier_match=quantity_modifier_match_threshold,
            object_expansion=object_expansion_threshold,
        )
        with self._lock:
            scorer = self._get_scorer(
                str(Path(relations_path).resolve()),
                str(Path(quantities_path).resolve()),
                embedding_model,
                semantic_mapping,
            )
            if extra_object_type_penalty < 0 or extra_object_count_penalty < 0:
                raise ValueError("Extra-object penalty weights must be non-negative")
            if quantity_score_strength < 0:
                raise ValueError("quantity_score_strength must be non-negative")
            if quantity_log_tolerance <= 0:
                raise ValueError("quantity_log_tolerance must be greater than zero")
            if max_expanded_objects is not None and max_expanded_objects <= 0:
                raise ValueError("max_expanded_objects must be positive or None")
            if not isinstance(scene_k, int) or not 1 <= scene_k:
                raise ValueError("scene_k must be a positive integer")
            return scorer.score(
                Q,
                D,
                object_match_threshold,
                extra_object_type_penalty,
                extra_object_count_penalty,
                quantity_score_strength,
                quantity_log_tolerance,
                quantity_modifier_match_threshold,
                object_expansion_threshold,
                max_expanded_objects,
                penalize_unmentioned_objects,
                scene_fallback,
                scene_verbose,
                scene_k,
                scene_seed,
                scene_temperature,
                scene_deterministic,
                scene_cache_path,
                scene_checkpoint,
            )
