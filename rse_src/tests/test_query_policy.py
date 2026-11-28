"""Offline policy regressions: Qwen inference is stubbed, no model download."""

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from rse.config import AppConfig, QueryThresholds
from rse.scoring.engine import QuantitySimilarityScorer
from rse.scoring.service import ScoringService

FIX = Path(__file__).parent / "fixtures"


def service(tmp_path, **thresholds):
    cfg = AppConfig.load(root=tmp_path)
    return ScoringService(
        replace(
            cfg,
            search=replace(
                cfg.search, semantic_mapping=False, thresholds=QueryThresholds(**thresholds)
            ),
            paths=replace(
                cfg.paths, relations=FIX / "relations.jsonl", quantities=FIX / "quantities.jsonl"
            ),
        )
    )


def inference(*args, **kwargs):
    return {
        "scene_similarity": 0.23,
        "features": [],
        "selection_cache": {"features": [], "selected": [], "evidence_pool": []},
    }


@pytest.mark.parametrize("query", ["a park", "not crowded park", "two cars and three unicorns"])
def test_qwen_always_wins(tmp_path, query):
    svc = service(tmp_path)
    with patch.object(
        QuantitySimilarityScorer, "_infer_scene_labels", side_effect=inference
    ) as mock:
        first = svc(query, {"car": 2, "person": 100})
        assert mock.called
        assert first["similarity_score"] == 0.23
        assert first["final_score"] == 0.23
        assert first["scene_selection_used_for_scoring"] is True
        second = svc(first["DNew"], {"car": 0})
        assert second["similarity_score"] == 0.23
        assert second["scene_selector_cache_hit"] is True
        assert mock.call_args.kwargs["selection_cache"] is not None


def test_qwen_error_does_not_fall_back(tmp_path):
    with patch.object(
        QuantitySimilarityScorer, "_infer_scene_labels", side_effect=ValueError("bad JSON")
    ):
        with pytest.raises(RuntimeError, match="Qwen scene interpretation failed"):
            service(tmp_path)("a park", {"car": 1})


def test_mapped_query_does_not_call_qwen(tmp_path):
    with patch.object(QuantitySimilarityScorer, "_infer_scene_labels") as mock:
        result = service(tmp_path)("two cars", {"car": 2})
        mock.assert_not_called()
        assert result["similarity_score"] == 1


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf")])
def test_threshold_validation(value):
    with pytest.raises(ValueError):
        QueryThresholds(any_match=value)


def test_config_and_overrides(tmp_path, monkeypatch):
    (tmp_path / "settings.json").write_text(
        json.dumps({"search": {"thresholds": {"object_match": 0.91}}})
    )
    monkeypatch.setenv("RSE_SEARCH__THRESHOLDS__ANY_MATCH", "0.88")
    cfg = AppConfig.load("settings.json", root=tmp_path)
    assert cfg.search.thresholds.object_match == 0.91
    assert cfg.search.thresholds.any_match == 0.88
    svc = service(tmp_path, object_match=0.93)
    with patch.object(QuantitySimilarityScorer, "score", return_value={}) as mock:
        svc("two cars", {"car": 2})
        assert mock.call_args.args[2] == 0.93
        svc.score(
            "two cars",
            {"car": 2},
            relations_path=FIX / "relations.jsonl",
            quantities_path=FIX / "quantities.jsonl",
            semantic_mapping=False,
            object_match_threshold=0.8,
        )
        assert mock.call_args.args[2] == 0.8


@patch.dict("sys.modules", {"rapidfuzz.fuzz": None})
def test_non_qwen_baselines(tmp_path):
    svc = service(tmp_path)
    for case in json.loads((FIX / "score_baselines.json").read_text()):
        actual = svc.score(
            case["query"],
            case["objects"],
            relations_path=FIX / "relations.jsonl",
            quantities_path=FIX / "quantities.jsonl",
            semantic_mapping=False,
            scene_fallback=False,
        )
        actual.pop("query_routing")  # New diagnostics do not alter legacy score fields.
        assert actual == case["expected"]


def test_threshold_change_invalidates_qwen_cache(tmp_path):
    with patch.object(
        QuantitySimilarityScorer, "_infer_scene_labels", side_effect=inference
    ) as mock:
        cached = service(tmp_path)("a park", {"car": 1})["DNew"]
        service(tmp_path, scene_evidence_cosine=0.9)(cached, {"car": 1})
        assert mock.call_args.kwargs["selection_cache"] is None


def test_any_threshold_changes_mapping(tmp_path):
    svc = service(tmp_path, any_match=0.9)
    engine = svc._get_scorer(
        str(FIX / "relations.jsonl"), str(FIX / "quantities.jsonl"), "unused", False
    )
    specs = [{"base_phrase": "rain", "raw_label": "rain"}]
    with patch.object(engine, "_any_phrase_similarity", return_value=(0.8, "test")):
        assert engine._match_phrase_to_any("rainy", specs) is None
        assert engine._match_phrase_to_any("rainy", specs, threshold=0.7) is not None
