"""Best-available policy regressions. Offline: no Qwen/embedding downloads."""

import json
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest

from rse.config import AppConfig
from rse.ranking.service import RankingService
from rse.scoring.engine import QuantitySimilarityScorer
from rse.scoring.models import Feature
from rse.scoring.scene import generate_candidates, interpret_query, register_quantity_spec
from rse.scoring.service import ScoringService
from rse.web.schemas import SearchResponse

REF = Path(__file__).resolve().parents[1] / "data/reference"


def scorer():
    s = QuantitySimilarityScorer(
        REF / "yoloe26_object_relations.jsonl",
        REF / "english_quantity_ranges.jsonl",
        "unused",
        False,
    )
    s._scene_embedder_unavailable = True
    return s


def part(text, obj, spec=None, kind="explicit"):
    return dict(
        text=text,
        kind=kind,
        alternatives=[dict(features=[dict(object=obj, quantity=spec or {"mode": "present"})])],
    )


def infer(query, parts, counts=None, states=None, embedder=None):
    s = scorer()
    s._scene_embedder = embedder
    g = Mock(return_value=json.dumps({"parts": parts}))
    result = s._infer_scene_labels(
        query, counts or {}, generator=g, any_states=states, cache_path=None
    )
    assert g.call_count == 1
    json.dumps(result, allow_nan=False)
    return s, g, result


@pytest.mark.parametrize("preposition", ["under", "with"])
def test_bench_tree_queries_and_cached_counts(preposition):
    query = f"A few wooden benches {preposition} a tree"
    s, g, result = infer(
        query,
        [
            part(
                "A few wooden benches",
                "wooden bench",
                {"mode": "range", "min_count": 2, "max_count": 5},
            ),
            part(f"{preposition} a tree", "tree", kind="scene"),
        ],
        {"bench": 3, "tree": 1},
    )
    assert [f["candidates"][0]["label"] for f in result["features"]] == ["bench", "tree"]
    assert result["scene_similarity"] == 1
    assert all(f["effective_weight"] == 1 for f in result["features"])
    cached = s._infer_scene_labels(
        query, {"bench": 0, "tree": 1}, selection_cache=result["selection_cache"]
    )
    assert cached["scene_similarity"] == 0.5
    assert g.call_count == 1


@pytest.mark.parametrize(
    "query,obj",
    [
        ("2 cars", "automobile"),
        ("with a tree", "tree"),
        ("BMW X5", "car"),
        ("cars 5 minutes ago", "car"),
        ("a building", "building"),
    ],
)
def test_old_numeric_and_container_gates_do_not_reject(query, obj):
    _, _, result = infer(query, [part(query, obj)])
    assert len(result["features"]) == 1
    assert result["features"][0]["candidates"]


@pytest.mark.parametrize(
    "value,expected",
    [
        ({"mode": "invalid"}, {"mode": "present"}),
        (None, {"mode": "present"}),
        ({"mode": []}, {"mode": "present"}),
        (
            {"mode": "range", "min_count": -3.5, "max_count": 2.9},
            {"mode": "range", "min_count": 0, "max_count": 2},
        ),
        (
            {"mode": "range", "min_count": 5, "max_count": 2},
            {"mode": "range", "min_count": 2, "max_count": 5},
        ),
        ({"mode": "range", "min_count": "NaN", "max_count": 2}, {"mode": "present"}),
        ({"mode": "range", "min_count": True, "max_count": 2}, {"mode": "present"}),
        ({"mode": "more", "min_count": 2}, {"mode": "more"}),
    ],
)
def test_quantity_repair(value, expected):
    p = part("cars", "car")
    p["alternatives"][0]["features"][0]["quantity"] = value
    fs = interpret_query("cars", {}, lambda _: json.dumps({"parts": [p]}))
    assert fs[0].quantity_spec == expected


@pytest.mark.parametrize(
    "raw", ["not JSON", '{"parts":[', "{}", '{"parts":[]}', '{"parts":[null,7,{}]}']
)
def test_invalid_response_uses_whole_query_once(raw):
    s = scorer()
    g = Mock(return_value=raw)
    out = s._infer_scene_labels("wooden bench", {"bench": 1}, generator=g, cache_path=None)
    assert g.call_count == 1 and out["scene_similarity"] == 1
    assert out["interpretation"]["status"] == "partial"
    assert out["interpretation"]["selected_parts"][0]["mapping"] == "whole_query_fallback"


def test_wrapped_json_and_invalid_feature_do_not_lose_valid_sibling():
    p = part("paraphrased text", "tree")
    p["alternatives"][0]["features"].insert(0, {"object": None})
    fs = interpret_query("a tree", {}, lambda _: "```json\n" + json.dumps({"parts": [p]}) + "\n```")
    assert len(fs) == 1 and fs[0].object_hint == "tree"
    assert fs.interpretation["status"] == "partial"


def test_second_alternative_after_unusable_first():
    p = part("trees", "tree")
    p["alternatives"].insert(0, {"features": [{"object": " "}]})
    fs = interpret_query("trees", {}, lambda _: json.dumps({"parts": [p]}))
    assert fs[0].object_hint == "tree"
    assert fs.interpretation["selected_parts"][0]["alternative"] == 2


@pytest.mark.parametrize(
    "second,expected,skipped",
    [
        (
            {"mode": "range", "min_count": 0, "max_count": 5},
            {"mode": "range", "min_count": 2, "max_count": 5},
            False,
        ),
        (
            {"mode": "range", "min_count": 0, "max_count": 1},
            {"mode": "range", "min_count": 2, "max_count": None},
            True,
        ),
    ],
)
def test_merge_ranges_or_keep_first(second, expected, skipped):
    first = {"mode": "range", "min_count": 2, "max_count": None}
    fs = interpret_query(
        "cars",
        {},
        lambda _: json.dumps(
            {"parts": [part("first", "car", first), part("second", "cars", second)]}
        ),
    )
    assert len(fs) == 1 and fs[0].quantity_spec == expected
    assert bool(fs.interpretation["skipped_parts"]) == skipped


def test_feature_limit_keeps_first_eight():
    fs = interpret_query(
        "objects",
        {},
        lambda _: json.dumps({"parts": [part(str(i), "object " + str(i)) for i in range(12)]}),
    )
    assert len(fs) == 8 and fs.interpretation["status"] == "partial"


def test_semantic_top_one_has_no_threshold_and_direct_match_wins():
    quantities = {}
    key = register_quantity_spec({"mode": "present"}, quantities)
    f = Feature("mysterious object", key, "object", 1, True, quantity_spec={"mode": "present"})
    labels = [(0, "car"), (1, "bench")]
    model = Mock()
    model.encode.return_value = np.array([[1.0, 0.0]])
    matrix = np.array([[-0.8, 0.6], [-0.2, -0.98]])
    cs = generate_candidates(model, [f], quantities, labels, matrix, min_object_cosine=0.99)
    assert len(cs) == 1 and cs[0].label == "bench" and cs[0].object_similarity < 0
    f = Feature("wooden bench", key, "bench", 1, True, quantity_spec={"mode": "present"})
    model.encode.side_effect = AssertionError("Direct mapping must not encode")
    cs = generate_candidates(model, [f], quantities, labels, matrix)
    assert cs[0].label == "bench"


def test_model_failure_still_maps_query_without_model_dependencies():
    s = scorer()
    g = Mock(side_effect=RuntimeError("Qwen unavailable"))
    out = s._infer_scene_labels("unknown concept", {}, generator=g, cache_path=None)
    assert out["features"][0]["candidates"] and g.call_count == 1
    assert out["interpretation"]["status"] == "partial"


@pytest.mark.parametrize("state,expected", [("$Any$Yes", 0), ("$Any$No", 1), (None, 0)])
def test_weather_absence_uses_boolean_state_and_missing_is_not_absence(state, expected):
    s, g, out = infer(
        "no rain",
        [part("no rain", "rain", {"mode": "absent"})],
        states={"rain/storm": state} if state else {},
    )
    assert out["scene_similarity"] == expected
    cached = s._infer_scene_labels(
        "no rain", {}, any_states={"rain/storm": "$Any$No"}, selection_cache=out["selection_cache"]
    )
    assert cached["scene_similarity"] == 1 and g.call_count == 1


def test_mixed_weather_object_public_cache_roundtrip(tmp_path):
    svc = ScoringService(AppConfig.load(root=tmp_path))
    options = dict(
        relations_path=REF / "yoloe26_object_relations.jsonl",
        quantities_path=REF / "english_quantity_ranges.jsonl",
        semantic_mapping=False,
        scene_cache_path=None,
    )
    s = svc._get_scorer(
        str(options["relations_path"]),
        str(options["quantities_path"]),
        svc.config.search.embedding_model,
        False,
    )
    s._scene_generator = Mock(
        return_value=json.dumps(
            {
                "parts": [
                    part("benches", "wooden bench"),
                    part("without rain", "rain", {"mode": "absent"}),
                ]
            }
        )
    )
    first = svc.score("benches without rain", {"bench": 2, "rain/storm": "$Any$No"}, **options)
    second = svc.score(first["DNew"], {"bench": 2, "rain/storm": "$Any$Yes"}, **options)
    assert first["similarity_score"] == 1 and second["similarity_score"] == 0.5
    assert second["scene_selector_cache_hit"] and s._scene_generator.call_count == 1


def sample(i):
    return dict(
        sample_id=i,
        source_id="test",
        source_type="manual",
        detected_objects={"car": i},
        weather_objects={},
        yolo_objects={"car": i},
        captured_at="2026-10-24T00:00:00Z",
        age_minute=i,
        image_available=False,
        image_data_url=None,
    )


def test_temporal_and_sample_failures_are_isolated():
    repo = Mock(samples=Path("samples.sqlite"), locations=Path("locations.sqlite"))
    repo.samples_in_scope.return_value = [sample(1), sample(2)]
    repo.source_locations.return_value = {}
    parsed = {"query": "cars"}
    score = Mock(side_effect=[ValueError("bad sample"), {"similarity_score": 0.8, "DNew": parsed}])
    rank = RankingService(repo, Mock(side_effect=RuntimeError("temporal down")), score)
    result = rank.rank("cars")
    assert result["time_scope"]["start"] == 0 and result["time_scope"]["end"] == 29
    assert result["sources"][0]["sample_count"] == 1
    assert result["sources"][0]["mean_score"] == 0.8 and len(result["warnings"]) == 2
    SearchResponse.model_validate(result)


def test_all_bad_samples_report_empty_result_not_successful_matches():
    repo = Mock(samples=Path("samples.sqlite"), locations=Path("locations.sqlite"))
    repo.samples_in_scope.return_value = [sample(1)]
    repo.source_locations.return_value = {}
    result = RankingService(
        repo, lambda _: {"start": 0, "end": 29}, Mock(side_effect=ValueError("bad"))
    ).rank("cars")
    assert not result["sources"] and any(
        "No images could be scored" in w for w in result["warnings"]
    )


def test_nlp_embedding_runtime_failure_retries_lexically(tmp_path):
    svc = ScoringService(AppConfig.load(root=tmp_path))
    options = dict(
        relations_path=REF / "yoloe26_object_relations.jsonl",
        quantities_path=REF / "english_quantity_ranges.jsonl",
        semantic_mapping=False,
        scene_cache_path=None,
    )
    engine = svc._get_scorer(
        str(options["relations_path"]),
        str(options["quantities_path"]),
        svc.config.search.embedding_model,
        False,
    )
    engine.semantic_model = Mock()
    engine.semantic_model.encode.side_effect = RuntimeError("embedding device unavailable")
    engine._scene_generator = Mock(
        return_value=json.dumps({"parts": [part("odd condition", "bench")]})
    )
    result = svc.score("two purple peculiarwidgets under a tree", {"bench": 1}, **options)
    assert result["similarity_score"] == 1
    assert engine.semantic_model is None
    assert engine._scene_generator.call_count == 1


def test_full_class_catalog_preserves_all_source_entries_and_working_directory(
    tmp_path, monkeypatch
):
    from rse.scoring.scene import build_scene_prompt, load_class_catalog

    source = json.loads((REF / "yoloe26_classes_no_weather.json").read_text())
    expected = sorted((int(i), name) for i, name in source["classes"].items())
    monkeypatch.chdir(tmp_path)
    rows = load_class_catalog()
    assert list(rows) == expected and len(rows) == source["allowed_class_count"]
    prompt = build_scene_prompt("a bench under a tree", {})
    lines = dict(line.split("=", 1) for line in prompt.splitlines() if "=" in line)
    assert json.loads(lines["YOLOE_CLASSES"]) == [name for _, name in expected]
    assert "smile" not in json.loads(lines["YOLOE_CLASSES"])
    assert "joyful" not in json.loads(lines["YOLOE_CLASSES"])
    assert json.loads(lines["USER_QUERY"]) == "a bench under a tree"


def test_dynamic_enum_rejects_removed_and_invented_labels():
    from jsonschema import Draft202012Validator

    from rse.scoring.qwen_protocol import SCENE_SCHEMA
    from rse.scoring.scene import load_class_catalog, scene_output_schema

    schema = scene_output_schema([name for _, name in load_class_catalog()])
    validator = Draft202012Validator(schema)
    for label in ["bench", "tree", "plant", "wooden spoon", "rain/storm"]:
        validator.validate({"parts": [part("query", label)]})
    for label in ["smile", "joyful", "happiness", "beautiful", "run", "scene", "traffic jam"]:
        assert list(validator.iter_errors({"parts": [part("query", label)]}))
    assert (
        "enum"
        not in SCENE_SCHEMA["properties"]["parts"]["items"]["properties"]["alternatives"]["items"][
            "properties"
        ]["features"]["items"]["properties"]["object"]
    )


def test_actual_constrained_grammar_accepts_catalog_and_rejects_unlisted_word():
    from lmformatenforcer import JsonSchemaParser

    from rse.scoring.scene import load_class_catalog, scene_output_schema

    schema = scene_output_schema([name for _, name in load_class_catalog()])
    for label, valid in [
        ("smile", False),
        ("happiness", False),
        ("bench", True),
        ("tree", True),
        ("plant", True),
        ("wooden spoon", True),
        ("rain/storm", True),
        ("joyful", False),
    ]:
        parser = JsonSchemaParser(schema)
        allowed = True
        for char in json.dumps({"parts": [part("query", label)]}, separators=(",", ":")):
            if char not in parser.get_allowed_characters():
                allowed = False
                break
            parser = parser.add_character(char)
        assert allowed == valid
        if valid:
            assert parser.can_end()


def test_real_generator_entry_receives_same_catalog_in_prompt_and_schema():
    from rse.scoring.scene import WEATHER_OUTPUT_LABELS, QwenGenerator, interpret_query

    generator = object.__new__(QwenGenerator)
    received = {}

    def capture(messages, *, schema=None):
        received.update(messages=messages, schema=schema)
        return json.dumps({"parts": [part("bench", "bench")]})

    generator.generate_messages = capture
    interpret_query("bench", {}, generator)
    lines = dict(
        line.split("=", 1)
        for line in received["messages"][1]["content"].splitlines()
        if "=" in line
    )
    names = json.loads(lines["YOLOE_CLASSES"])
    enum = received["schema"]["properties"]["parts"]["items"]["properties"]["alternatives"][
        "items"
    ]["properties"]["features"]["items"]["properties"]["object"]["enum"]
    assert enum == list(dict.fromkeys(names + list(WEATHER_OUTPUT_LABELS)))
    assert (
        len(names)
        == json.loads((REF / "yoloe26_classes_no_weather.json").read_text())["allowed_class_count"]
    )


def test_catalog_changes_invalidate_prompt_fingerprint(tmp_path, monkeypatch):
    import rse.scoring.scene as scene

    path = tmp_path / "classes.json"
    path.write_text(json.dumps({"classes": {"402": "bench"}}))
    monkeypatch.setattr(scene, "DEFAULT_CLASS_CATALOG", path)
    first = scene.scene_prompt_fingerprint()
    path.write_text(json.dumps({"classes": {"402": "bench", "4200": "tree"}}))
    assert first != scene.scene_prompt_fingerprint()
    assert len(scene.load_class_catalog()) == 2


def test_catalog_change_recompiles_public_dnew(tmp_path, monkeypatch):
    import rse.scoring.scene as scene

    path = tmp_path / "classes.json"
    path.write_text(json.dumps({"classes": {"402": "bench"}}))
    monkeypatch.setattr(scene, "DEFAULT_CLASS_CATALOG", path)
    svc = ScoringService(AppConfig.load(root=tmp_path))
    options = dict(
        relations_path=REF / "yoloe26_object_relations.jsonl",
        quantities_path=REF / "english_quantity_ranges.jsonl",
        semantic_mapping=False,
        scene_cache_path=None,
    )
    engine = svc._get_scorer(
        str(options["relations_path"]),
        str(options["quantities_path"]),
        svc.config.search.embedding_model,
        False,
    )
    engine._scene_generator = Mock(
        return_value=json.dumps({"parts": [part("wooden benches", "bench")]})
    )
    first = svc.score("wooden benches", {"bench": 1}, **options)
    cached = svc.score(first["DNew"], {"bench": 2}, **options)
    assert cached["scene_selector_cache_hit"] and engine._scene_generator.call_count == 1
    path.write_text(json.dumps({"classes": {"402": "bench", "4200": "tree"}}))
    changed = svc.score(first["DNew"], {"bench": 2}, **options)
    assert not changed["scene_selector_cache_hit"] and engine._scene_generator.call_count == 2


def test_context_overflow_does_not_truncate_catalog(monkeypatch):
    import sys
    from types import SimpleNamespace

    from rse.scoring.qwen_protocol import InterpretationUnavailable
    from rse.scoring.scene import QwenGenerator, build_scene_prompt

    adapter = SimpleNamespace(build_transformers_prefix_allowed_tokens_fn=lambda *a: lambda *b: [])
    monkeypatch.setitem(sys.modules, "lmformatenforcer.integrations.transformers", adapter)

    class Batch(dict):
        def to(self, device):
            return self

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]

        def __call__(self, text, **kwargs):
            assert kwargs["truncation"] is False
            count = json.loads((REF / "yoloe26_classes_no_weather.json").read_text())[
                "allowed_class_count"
            ]
            assert f"YOLOE_CLASS_COUNT={count}" in text
            return Batch(input_ids=np.zeros((1, 5000)), attention_mask=np.ones((1, 5000)))

    gen = object.__new__(QwenGenerator)
    gen.tokenizer = Tokenizer()
    gen.model = SimpleNamespace(
        device="cpu", config=SimpleNamespace(max_position_embeddings=6000), generate=Mock()
    )
    with pytest.raises(InterpretationUnavailable, match="Catalog was not truncated"):
        gen._generate_messages([{"role": "user", "content": build_scene_prompt("bench", {})}])
    gen.model.generate.assert_not_called()


def test_object_catalog_metadata_original_ids_and_semantic_examples():
    source = json.loads((REF / "yoloe26_classes_no_weather.json").read_text())
    classes = source["classes"]
    assert source["allowed_class_count"] == len(classes)
    assert source["original_class_count"] == source["removed_class_count"] + len(classes)
    policy = source["object_filter"]
    assert policy["input_class_count"] == policy["removed_class_count"] + len(classes)
    assert (
        source["removed_class_count"]
        == policy["previous_weather_removed_class_count"] + policy["removed_class_count"]
    )
    assert len(set(classes.values())) == len(classes)
    for class_id, label in {
        "402": "bench",
        "4253": "tree",
        "3093": "plant",
        "4538": "wooden spoon",
        "3338": "red flag",
        "726": "car",
        "2163": "person",
        "2864": "orange",
        "4410": "watch",
    }.items():
        assert classes[class_id] == label
    for label in [
        "smile",
        "happiness",
        "emotion",
        "beautiful",
        "run",
        "joyful",
        "scene",
        "traffic jam",
        "forest",
        "city",
        "party",
        "cartoon style",
        "fiction",
    ]:
        assert label not in classes.values()


class BuildingEmbedder:
    """Controlled cosine values; does not claim real-model semantic accuracy."""

    def get_sentence_embedding_dimension(self):
        return 2

    def encode(self, names, **kwargs):
        return np.array(
            [
                [1.0, 0.0]
                if name in {"building", "glass building", "brick building"}
                else [0.0, 1.0]
                for name in names
            ]
        )


def test_image_building_counts_aggregate_and_cache_roundtrip(tmp_path):
    svc = ScoringService(AppConfig.load(root=tmp_path))
    options = dict(
        relations_path=REF / "yoloe26_object_relations.jsonl",
        quantities_path=REF / "english_quantity_ranges.jsonl",
        semantic_mapping=False,
        scene_cache_path=None,
    )
    s = svc._get_scorer(
        str(options["relations_path"]),
        str(options["quantities_path"]),
        svc.config.search.embedding_model,
        False,
    )
    s._scene_embedder = BuildingEmbedder()
    s._scene_generator = Mock(
        return_value=json.dumps(
            {
                "parts": [
                    part(
                        "at least 3 buildings",
                        "building",
                        {"mode": "range", "min_count": 3, "max_count": None},
                    )
                ]
            }
        )
    )
    first = svc.score(
        "a pleasant place with at least 3 buildings",
        {"building": 1, "glass building": 2, "brick building": 1},
        **options,
    )
    f = first["scene_inference"]["features"][0]
    assert f["observed"] == 4 and f["preference_score"] == 1
    assert set(first["qwen_inferred_objects"][0]["matched_in_D"]) == {
        "building",
        "glass building",
        "brick building",
    }
    second = svc.score(first["DNew"], {"glass building": 3}, **options)
    assert second["scene_selector_cache_hit"] and second["similarity_score"] == 1
    assert s._scene_generator.call_count == 1
    assert second["scene_inference"]["features"][0]["observed"] == 3
    from dataclasses import replace

    s.thresholds = replace(s.thresholds, qwen_image_match=0.70)
    changed = svc.score(first["DNew"], {"glass building": 3}, **options)
    assert not changed["scene_selector_cache_hit"]
    assert s._scene_generator.call_count == 2


@pytest.mark.parametrize(
    "spec,expected",
    [
        ({"mode": "present"}, 1),
        ({"mode": "absent"}, 0),
        ({"mode": "range", "min_count": 3, "max_count": 3}, 1),
        ({"mode": "more"}, 3 / 13),
        ({"mode": "less", "require_presence": False}, 10 / 13),
    ],
)
def test_image_expansion_all_quantity_modes(spec, expected):
    s, g, result = infer(
        "buildings",
        [part("buildings", "building", spec)],
        {"glass building": 2, "brick building": 1},
        embedder=BuildingEmbedder(),
    )
    assert result["features"][0]["observed"] == 3
    assert result["scene_similarity"] == pytest.approx(expected)
    # Even malformed duplicate cached evidence cannot double count a class.
    cache = result["selection_cache"]
    cache["evidence_pool"][0] += cache["evidence_pool"][0][:]
    again = s._infer_scene_labels(
        "buildings", {"glass building": 2, "brick building": 1}, selection_cache=cache
    )
    assert again["features"][0]["observed"] == 3


def test_image_embedding_threshold_negative_direction_and_alias():
    from types import SimpleNamespace

    s = scorer()
    labels = [(1, "building"), (2, "glass building"), (3, "house"), (4, "tree")]
    matrix = np.array([[1, 0, 0], [1, 0, 0], [0.7, np.sqrt(1 - 0.7**2), 0], [0, 0, 1]])

    def pool(label, mode="present", maximum=None):
        return s._image_evidence_pool(
            label, SimpleNamespace(mode=mode, max_count=maximum), labels, matrix
        )

    assert {x["label"] for x in pool("building")} == {"building", "glass building", "house"}
    assert {x["label"] for x in pool("building", "absent")} == {"building", "glass building"}
    assert {x["label"] for x in pool("building", "range", 0)} == {"building", "glass building"}
    assert "building" in {x["label"] for x in pool("glass building")}
    assert (
        next(x for x in pool("building") if x["label"] == "glass building")["method"] == "embedding"
    )
    s.surface_aliases_by_label["car"] = {"car", "automobile"}
    rows = s._image_evidence_pool(
        "car",
        SimpleNamespace(mode="present", max_count=None),
        [(1, "car"), (2, "automobile"), (3, "carpet"), (4, "car wheel")],
        None,
    )
    assert [(x["label"], x["method"]) for x in rows] == [("car", "exact"), ("automobile", "alias")]


def test_image_embedding_compiled_once_and_full_detector_catalog_used():
    class Embedder:
        calls = 0

        def get_sentence_embedding_dimension(self):
            return 3

        def encode(self, names, **kwargs):
            self.calls += 1
            values = {"vehicle": [1, 0, 0], "car": [0.8, 0.6, 0], "dog": [0, 0, 1]}
            return np.array([values.get(name, [0, 1, 0]) for name in names])

    s = scorer()
    model = Embedder()
    generator = Mock(return_value=json.dumps({"parts": [part("vehicle", "vehicle")]}))
    result = s._infer_scene_labels(
        "vehicle", {"car": 2, "dog": 1}, generator=generator, embedding_model=model, cache_path=None
    )
    assert result["features"][0]["observed"] == 2
    matches = result["selection_cache"]["evidence_pool"][0]
    assert any(x["label"] == "car" and x["method"] == "embedding" for x in matches)
    # The input catalog includes detector-only classes removed from Qwen's enum.
    assert s._image_label_matrix[1].shape[0] == 4585
    with patch.object(
        model, "encode", side_effect=AssertionError("must not encode for next image")
    ):
        cached = s._infer_scene_labels(
            "vehicle", {"car": 3}, selection_cache=result["selection_cache"]
        )
        assert cached["features"][0]["observed"] == 3
        s._infer_scene_labels(
            "vehicle", {"car": 1}, generator=generator, embedding_model=model, cache_path=None
        )
    assert model.calls == 1


def test_image_embedding_failure_preserves_exact_only():
    class BrokenEmbedder:
        def get_sentence_embedding_dimension(self):
            raise RuntimeError("offline")

    s = scorer()
    result = s._infer_scene_labels(
        "building",
        {"glass building": 2},
        generator=lambda _: json.dumps({"parts": [part("building", "building")]}),
        embedding_model=BrokenEmbedder(),
        cache_path=None,
    )
    assert result["features"][0]["observed"] == 0
    assert result["scene_similarity"] == 0
    cached = s._infer_scene_labels(
        "building", {"building": 2, "glass building": 5}, selection_cache=result["selection_cache"]
    )
    assert cached["features"][0]["observed"] == 2
    assert cached["scene_similarity"] == 1


def test_image_suffix_never_bypasses_embedding_threshold():
    from types import SimpleNamespace

    s = scorer()
    labels = [(1, "building"), (2, "glass building")]
    q = SimpleNamespace(mode="present", max_count=None)
    for matrix in [None, np.eye(2)]:
        for name in ["building", "glass building"]:
            pool = s._image_evidence_pool(name, q, labels, matrix)
            assert [(x["label"], x["method"]) for x in pool] == [(name, "exact")]
