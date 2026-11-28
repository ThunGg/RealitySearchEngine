"""Offline regressions for quantity-mode parsing, scoring, repair and cache reuse."""

import copy
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from rse.config import AppConfig, QueryThresholds
from rse.scoring.engine import QuantitySimilarityScorer
from rse.scoring.scene import build_scene_prompt, interpret_query, register_quantity_spec
from rse.scoring.service import ScoringService

FIX = Path(__file__).parent / "fixtures"


def feature(mode="more", **quantity):
    return dict(object="car", quantity=dict(mode=mode, **quantity))


def response(mode="more", **quantity):
    return dict(
        parts=[
            dict(
                text="traffic jam",
                kind="scene",
                alternatives=[dict(features=[feature(mode, **quantity)])],
            )
        ]
    )


def scorer():
    return QuantitySimilarityScorer(
        FIX / "relations.jsonl", FIX / "quantities.jsonl", "unused", False
    )


def score_spec(spec, count, scale=10):
    s = scorer()
    s.thresholds = QueryThresholds(qwen_count_scale=scale)
    quantities = {}
    key = register_quantity_spec(spec, quantities)
    return s._qwen_quantity_score(count, quantities[key])


@pytest.mark.parametrize("mode,direction", [("more", 1), ("less", -1)])
def test_direction_is_monotonic(mode, direction):
    counts = [0, 1, 2, 5, 10, 20, 50, 100, 1000]
    scores = [score_spec(dict(mode=mode), n) for n in counts]
    assert all(0 <= x <= 1 for x in scores)
    assert all(direction * (b - a) > 0 for a, b in zip(scores, scores[1:]))
    assert scores[-1] != scores[-2]


@pytest.mark.parametrize(
    "mode,count,expected",
    [
        ("present", 0, 0),
        ("present", 1, 1),
        ("present", 100, 1),
        ("absent", 0, 1),
        ("absent", 1, 0),
        ("absent", 100, 0),
    ],
)
def test_presence_and_absence(mode, count, expected):
    assert score_spec(dict(mode=mode), count) == expected


def test_less_with_presence():
    spec = dict(mode="less", require_presence=True)
    assert score_spec(spec, 0) == 0
    assert score_spec(spec, 1) > score_spec(spec, 2) > score_spec(spec, 100) > 0


@pytest.mark.parametrize(
    "low,high,inside,outside", [(7, 7, 7, 8), (0, 9, 9, 10), (10, None, 100, 9)]
)
def test_numeric_range_keeps_existing_semantics(low, high, inside, outside):
    spec = dict(mode="range", min_count=low, max_count=high)
    assert score_spec(spec, inside) == 1
    assert score_spec(spec, outside) < 1


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"mode": "bogus"},
        {"mode": []},
        {"mode": "more", "min_count": 1},
        {"mode": "more", "max_count": None},
        {"mode": "less", "min_count": 0},
        {"mode": "present", "require_presence": True},
        {"mode": "less", "require_presence": "true"},
        {"mode": "range", "min_count": 1},
        {"mode": "range", "min_count": True, "max_count": 2},
        {"mode": "range", "min_count": 4, "max_count": 2},
        {"mode": "range", "min_count": -1, "max_count": 2},
        {"mode": "range", "min_count": 1.5, "max_count": 2},
        {"mode": "range", "min_count": 1, "max_count": "infinity"},
    ],
)
def test_invalid_spec_rejected(bad):
    with pytest.raises(ValueError):
        register_quantity_spec(bad, {})


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_config_rejects_invalid_scale(value):
    with pytest.raises(ValueError):
        QueryThresholds(qwen_count_scale=value)


def test_scale_from_config_and_no_bounds_for_directions(tmp_path, monkeypatch):
    monkeypatch.setenv("RSE_SEARCH__THRESHOLDS__QWEN_COUNT_SCALE", "20")
    assert AppConfig.load(root=tmp_path).search.thresholds.qwen_count_scale == 20
    assert score_spec({"mode": "more"}, 20, 20) == 0.5
    assert score_spec({"mode": "more"}, 20, 10) > 0.5
    qs = {}
    q = qs[register_quantity_spec({"mode": "more"}, qs)]
    assert q.min_count is q.max_count is q.representative_count is None


def test_prompt_contains_complete_catalog_once_and_no_scoring_cutoffs():
    from rse.scoring.scene import load_class_catalog

    prompt = build_scene_prompt("", {})
    lines = dict(line.split("=", 1) for line in prompt.splitlines() if "=" in line)
    names = [name for _, name in load_class_catalog()]
    assert json.loads(lines["YOLOE_CLASSES"]) == names
    assert int(lines["YOLOE_CLASS_COUNT"]) == len(names)
    assert prompt.count("YOLOE_CLASSES=") == 1
    assert "OUTPUT_SCHEMA=" in prompt
    assert "qwen_count_scale" not in prompt


def test_parse_minimal_schema_without_generated_metadata():
    p = response()
    gen = Mock(return_value=json.dumps(p))
    qs = {}
    fs = interpret_query("traffic jam", qs, gen)
    assert gen.call_count == 1 and fs[0].weight == 1.0
    assert fs[0].quantity_spec == {"mode": "more"}
    assert fs[0].inferred_quantity_range is None
    assert fs[0].source_parts[0]["interpretation_status"] == "approximate"


def test_extra_quantity_fields_are_repaired_without_regeneration():
    bad = response()
    bad["parts"][0]["alternatives"][0]["features"][0]["quantity"] = {"mode": "more", "min_count": 5}
    g = Mock(return_value=json.dumps(bad))
    qs = {}
    fs = interpret_query("traffic jam", qs, g)
    assert fs[0].quantity_spec == {"mode": "more"}
    assert qs and g.call_count == 1
    assert fs.interpretation["repairs"]


class Embedder:
    def get_sentence_embedding_dimension(self):
        return 3

    def encode(self, texts, **kwargs):
        return np.tile(np.array([1.0, 0.2, 0.3]), (len(texts), 1))


def test_real_inference_path_cache_and_more_order():
    s = scorer()
    g = Mock(return_value=json.dumps(response()))
    r = s._infer_scene_labels(
        "traffic jam",
        {"car": 1},
        generator=g,
        embedding_model=Embedder(),
        k=1,
        cache_path=None,
        deterministic=True,
    )
    scores = [r["scene_similarity"]]
    for n in [5, 20, 100]:
        r = s._infer_scene_labels("traffic jam", {"car": n}, selection_cache=r["selection_cache"])
        scores.append(r["scene_similarity"])
        assert r["features"][0]["quantity"]["mode"] == "more"
        assert r["features"][0]["quantity"]["min_count"] is None
        json.dumps(r, allow_nan=False)
    assert g.call_count == 1 and all(b > a for a, b in zip(scores, scores[1:]))


def test_mixed_query_keeps_scene_and_numeric_requirement():
    query = "happy place with a lot of trees and less than 10 people"
    p = dict(
        parts=[
            dict(
                text="happy place",
                kind="scene",
                features=[dict(feature("present"), object="flower")],
            ),
            dict(text="a lot of trees", kind="explicit", features=[dict(feature(), object="tree")]),
            dict(
                text="less than 10 people",
                kind="explicit",
                features=[dict(feature("range", min_count=0, max_count=9), object="person")],
            ),
        ]
    )
    for part in p["parts"]:
        part["alternatives"] = [{"features": part.pop("features")}]
    qs = {}
    fs = interpret_query(query, qs, lambda _: json.dumps(p))
    by_name = {f.object_hint: f for f in fs}
    assert by_name["tree"].quantity_spec == {"mode": "more"}
    assert qs[by_name["person"].quantity].max_count == 9
    assert by_name["flower"].explicit is False
    assert by_name["flower"].source_parts[0]["text"] == "happy place"


def test_public_score_dnew_cache_roundtrip(tmp_path):
    config = AppConfig.load(root=tmp_path)
    service = ScoringService(config)
    opts = dict(
        relations_path=(FIX / "relations.jsonl").resolve(),
        quantities_path=(FIX / "quantities.jsonl").resolve(),
        semantic_mapping=False,
        scene_k=1,
        scene_cache_path=None,
    )
    engine = service._get_scorer(
        str(opts["relations_path"]),
        str(opts["quantities_path"]),
        config.search.embedding_model,
        False,
    )
    generator = Mock(return_value=json.dumps(response()))
    engine._scene_generator = generator
    engine._scene_embedder = Embedder()
    first = service.score("traffic jam", {"car": 1}, **opts)
    second = service.score(first["DNew"], {"car": 50}, **opts)
    assert second["scene_selector_cache_hit"] is True
    assert second["similarity_score"] > first["similarity_score"]
    assert generator.call_count == 1
    assert second["qwen_inferred_objects"][0]["quantity"]["mode"] == "more"
    # Old selector version must trigger regeneration, not reuse old range interpretations.
    stale = copy.deepcopy(first["DNew"])
    stale["scene_selector"]["config"]["selector_version"] = 13
    third = service.score(stale, {"car": 50}, **opts)
    assert generator.call_count == 2 and third["scene_selector_cache_hit"] is False
