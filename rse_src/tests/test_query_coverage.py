"""Semantic-coverage routing regressions; no downloads or real Qwen inference."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from rse.config import AppConfig
from rse.scoring.engine import QuantitySimilarityScorer
from rse.scoring.service import ScoringService

FIX = Path(__file__).parent / "fixtures"


def service(tmp_path, **options):
    cfg = AppConfig.load(root=tmp_path)
    cfg = replace(
        cfg,
        search=replace(cfg.search, semantic_mapping=False, **options),
        paths=replace(
            cfg.paths, relations=FIX / "relations.jsonl", quantities=FIX / "quantities.jsonl"
        ),
    )
    return ScoringService(cfg)


def inference(*args, **kwargs):
    return {
        "scene_similarity": 0.23,
        "features": [],
        "selection_cache": {"features": [], "selected": [], "evidence_pool": []},
    }


@pytest.mark.parametrize(
    "query",
    [
        "two cars",
        "two cars and one bus",
        "two cars, one bus",
        "at least two people",
        "no more than four cars",
        "no cars",
        "not two cars",
        "two automobiles",
        "a car",
        "an automobile",
        "Please, show me two cars.",
        "Can you please find me two cars?",
        "I am looking for two cars",
        "I would like a car",
        "two cars, please!",
    ],
)
def test_supported_quantity_requests_stay_nlp(tmp_path, query):
    with patch.object(QuantitySimilarityScorer, "_infer_scene_labels") as qwen:
        result = service(tmp_path)(query, {"car": 2, "person": 3, "bus": 1})
        qwen.assert_not_called()
    assert result["query_routing"]["selected_path"] == "nlp"
    assert result["query_routing"]["unhandled_text"] == []
    assert result["query_routing"]["issues"] == []


@pytest.mark.parametrize(
    "query, unhandled",
    [
        ("two red cars", "red"),
        ("two beautiful automobiles", "beautiful"),
        ("two cars near one bus", "near"),
        ("two cars or one bus", "or"),
        ("two cars without people", "without"),
        ("two cars that are moving", "moving"),
        ("only two cars", "only"),
        ("two cars and a quiet place", "quiet"),
        ("a beautiful park with two cars", "beautiful"),
        ("two cars in Singapore", "Singapore"),
        ("two cars within the past ten minutes", "past"),
        ("two cars except taxis", "except"),
        ("two cars with a clear view of the moon", "moon"),
        ("two cars and not a crowded park", "crowded"),
        ("two cars 🚫", "🚫"),
    ],
)
def test_unhandled_requirements_select_qwen(tmp_path, query, unhandled):
    with patch.object(
        QuantitySimilarityScorer, "_infer_scene_labels", side_effect=inference
    ) as qwen:
        result = service(tmp_path)(query, {"car": 2, "person": 3})
        qwen.assert_called_once()
        assert qwen.call_args.args[0] == query
    route = result["query_routing"]
    assert route["selected_path"] == "qwen"
    assert "unhandled_query_requirements" in route["reasons"]
    assert unhandled.casefold() in " ".join(route["unhandled_text"]).casefold()
    assert result["similarity_score"] == 0.23
    assert result["scene_selection_used_for_scoring"] is True


def test_mapping_acceptance_alone_does_not_prove_coverage(tmp_path):
    svc = service(tmp_path)
    engine = svc._get_scorer(
        str(FIX / "relations.jsonl"), str(FIX / "quantities.jsonl"), "unused", False
    )
    mapping = engine.map_labels(["red cars"], 0.99)[0]
    assert mapping["accepted"] is True
    assert mapping["method"] == "head_noun"
    with patch.object(QuantitySimilarityScorer, "_infer_scene_labels", side_effect=inference):
        assert svc("two red cars", {"car": 2})["query_routing"]["selected_path"] == "qwen"


def test_replay_keeps_routing_and_reuses_selector(tmp_path):
    svc = service(tmp_path)
    with patch.object(
        QuantitySimilarityScorer, "_infer_scene_labels", side_effect=inference
    ) as qwen:
        first = svc("two red cars", {"car": 2})
        second = svc(first["DNew"], {"car": 0})
        assert second["query_routing"] == first["query_routing"]
        assert second["scene_selector_cache_hit"]
        assert qwen.call_args.kwargs["selection_cache"] is not None


def test_detection_contents_do_not_decide_routing(tmp_path):
    svc = service(tmp_path)
    with patch.object(QuantitySimilarityScorer, "_infer_scene_labels", side_effect=inference):
        a = svc("two red cars", {"car": 2})
        b = svc("two red cars", {})
        assert a["query_routing"] == b["query_routing"]


def test_master_switch_and_coverage_switch(tmp_path):
    for options in ({"scene_fallback": False}, {"qwen_on_unhandled_requirements": False}):
        with patch.object(QuantitySimilarityScorer, "_infer_scene_labels") as qwen:
            result = service(tmp_path, **options)("two red cars", {"car": 2})
            qwen.assert_not_called()
            assert result["query_routing"]["selected_path"] == "nlp"
            assert result["query_routing"]["has_unhandled_requirements"]
    # Turning off coverage retains the old fallback for unknown objects.
    with patch.object(
        QuantitySimilarityScorer, "_infer_scene_labels", side_effect=inference
    ) as qwen:
        service(tmp_path, qwen_on_unhandled_requirements=False)("a park", {})
        qwen.assert_called_once()


def test_failure_does_not_silently_switch_back_to_nlp(tmp_path):
    with patch.object(
        QuantitySimilarityScorer, "_infer_scene_labels", side_effect=ValueError("bad JSON")
    ):
        with pytest.raises(RuntimeError, match="Qwen scene interpretation failed"):
            service(tmp_path)("two red cars", {"car": 2})


def test_environment_override(tmp_path, monkeypatch):
    monkeypatch.setenv("RSE_SEARCH__QWEN_ON_UNHANDLED_REQUIREMENTS", "false")
    assert not AppConfig.load(root=tmp_path).search.qwen_on_unhandled_requirements


@pytest.mark.parametrize("query", ["two visitors", "two groups of people", "two bikes"])
def test_lossy_or_ambiguous_alias_does_not_bypass_qwen(tmp_path, query):
    with patch.object(
        QuantitySimilarityScorer, "_infer_scene_labels", side_effect=inference
    ) as qwen:
        result = service(tmp_path)(query, {"person": 2, "bicycle": 2})
        qwen.assert_called_once()
    assert any(
        issue["reason"] == "unverified_natural_alias" for issue in result["query_routing"]["issues"]
    )
