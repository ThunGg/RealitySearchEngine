"""Quantity-aware similarity between a natural-language query and YOLOE counts.

Install the recommended optional dependencies for the best entity mapping:
    pip install sentence-transformers rapidfuzz

Public API:
    score_quantity_similarity(query, detected_objects, ...)

The returned ``query_elements`` list reports every extracted quantity-object
constraint and leading scene factor with its own satisfaction percentage and
the detector objects used as evidence.

The first call loads the two JSONL resources and, when available, builds one
semantic embedding matrix for the 4,585 YOLOE labels.  Both are cached, so
later calls only encode the few object phrases found in the query.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from .models import Feature

LOG = logging.getLogger("rse.scorer")

DEFAULT_RELATIONS_PATH = (
    Path(__file__).resolve().parents[2] / "data/reference/yoloe26_object_relations.jsonl"
)

DEFAULT_QUANTITIES_PATH = (
    Path(__file__).resolve().parents[2] / "data/reference/english_quantity_ranges.jsonl"
)

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

SCENE_GENERATOR_MODEL = "Qwen/Qwen3-4B-Instruct-2507"

SCENE_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"

ANY_VALUE = "$Any$"

ANY_YES = "$Any$Yes"

ANY_NO = "$Any$No"

ANY_VALUES = {ANY_VALUE, ANY_YES, ANY_NO}

Q_PREPROCESSING_VERSION = 2

_NEGATION_WORDS = {"no", "not", "without", "never", "neither", "nor"}

_NEGATION_PREFIX_RE = re.compile(
    r"^\s*(?:(?:is|are|was|were|be|being|been)\s+)?"
    r"(?P<neg>not|no|without|absence\s+of|lack\s+of|free\s+of)\s+",
    re.IGNORECASE,
)

_IRREGULAR = {
    "people": "person",
    "men": "man",
    "women": "woman",
    "children": "child",
    "buses": "bus",
    "benches": "bench",
    "mice": "mouse",
    "geese": "goose",
    "feet": "foot",
}

_IRREGULAR_PLURAL = {singular: plural for plural, singular in _IRREGULAR.items()}

_NATURAL_OBJECT_ALIASES_RAW = {
    # People
    "human": "person",
    "humans": "person",
    "human being": "person",
    "human beings": "person",
    "individual": "person",
    "individuals": "person",
    "folk": "person",
    "folks": "person",
    "group of people": "person",
    "group of persons": "person",
    "kid": "child",
    "kids": "child",
    "youngster": "child",
    "youngsters": "child",
    "gentleman": "man",
    "gentlemen": "man",
    "lady": "woman",
    "ladies": "woman",
    "walker": "pedestrian",
    "walkers": "pedestrian",
    "visitor": "person",
    "visitors": "person",
    # Road transportation
    "automobile": "car",
    "automobiles": "car",
    "auto": "car",
    "autos": "car",
    "motorcar": "car",
    "motorcars": "car",
    "road vehicle": "vehicle",
    "road vehicles": "vehicle",
    "cab": "taxi",
    "cabs": "taxi",
    "bike": "bicycle",
    "bikes": "bicycle",
    "two wheeler": "bicycle",
    "two wheelers": "bicycle",
    # Seating/furniture
    "seat": "chair",
    "seats": "chair",
    "sofa": "couch",
    "sofas": "couch",
    "settee": "couch",
    "settees": "couch",
    "place to sit": "chair",
    "places to sit": "chair",
    # These noun heads can match unrelated labels with similar spellings.
    "watercraft": "boat",
    "small watercraft": "boat",
    "transportation unit": "vehicle",
    "transportation units": "vehicle",
}

_STOP_AFTER_OBJECT = {
    "and",
    "or",
    "but",
    "with",
    "without",
    "near",
    "beside",
    "behind",
    "under",
    "above",
    "inside",
    "outside",
    "while",
    "where",
    "which",
    "that",
    "who",
    "is",
    "are",
    "was",
    "were",
    "be",
    "being",
    "been",
    "has",
    "have",
    "had",
    "can",
    "could",
    "should",
    "would",
    "do",
    "does",
    "did",
    "seen",
    "visible",
    "detected",
    "standing",
    "moving",
    "parked",
}

_NUMBER_SMALL = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}


def _norm(text: str) -> str:
    text = text.casefold().replace("_", " ").replace("-", " ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text)).strip()


def _singular_word(word: str) -> str:
    if word in _IRREGULAR:
        return _IRREGULAR[word]
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ches", "shes", "xes", "zes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _canonical(text: str) -> str:
    return " ".join(_singular_word(w) for w in _norm(text).split())


_NATURAL_OBJECT_ALIASES = {
    _canonical(source): _canonical(target) for source, target in _NATURAL_OBJECT_ALIASES_RAW.items()
}

_NATURAL_QUANTITY_ALIASES_RAW = {
    "overcrowded": "crowded",
    "congested": "crowded",
    "jam packed": "packed",
    "jam-packed": "packed",
    "heavily crowded": "crowded",
    "thinly populated": "few",
    "lightly populated": "few",
}

_NATURAL_QUANTITY_ALIASES = {
    _norm(source): _norm(target) for source, target in _NATURAL_QUANTITY_ALIASES_RAW.items()
}

_SCENE_CONTAINER_NOUNS = {
    "place",
    "area",
    "scene",
    "location",
    "space",
    "environment",
    "venue",
    "park",
    "road",
    "street",
    "room",
    "building",
    "field",
    "site",
    "zone",
    "path",
    "crossing",
    "hub",
}

_DENSITY_RANGE_TYPES = {
    "density_proxy",
    "capacity_relative",
    "activity_proxy",
    "spatial_proxy",
}

_CONCEPT_MEMBERS_RAW: dict[str, tuple[set[str], set[str]]] = {
    "people": (
        {
            "people",
            "persons",
            "humans",
            "crowd",
            "crowded place",
            "crowded area",
            "visitors",
        },
        {
            "person",
            "adult",
            "child",
            "man",
            "woman",
            "boy",
            "girl",
            "pedestrian",
            "visitor",
        },
    ),
    "children": (
        {"child", "children", "kids", "youngsters"},
        {"child", "boy", "girl", "kid"},
    ),
    "adults": (
        {"adult", "adults", "grown ups"},
        {"adult", "man", "woman"},
    ),
    "pedestrians": (
        {"pedestrian", "pedestrians", "walker", "walkers", "people walking"},
        {"pedestrian", "person", "walker"},
    ),
    "vehicles": (
        {"vehicle", "vehicles", "road vehicle", "road vehicles"},
        {
            "vehicle",
            "car",
            "taxi",
            "bus",
            "truck",
            "van",
            "motorcycle",
            "bicycle",
            "scooter",
            "lorry",
        },
    ),
    "motor_vehicles": (
        {"motor vehicle", "motor vehicles", "road traffic", "moving vehicles"},
        {"motor vehicle", "car", "taxi", "bus", "truck", "van", "motorcycle", "lorry"},
    ),
    "large_vehicles": (
        {"large vehicle", "large vehicles", "heavy vehicle", "heavy vehicles"},
        {"bus", "truck", "van", "lorry", "train"},
    ),
    "transportation_units": (
        {
            "transportation unit",
            "transportation units",
            "transport units",
            "public transport",
        },
        {"bus", "train", "taxi", "car", "van", "truck", "motorcycle"},
    ),
    "bicycles": (
        {"bicycle", "bicycles", "bike", "bikes"},
        {"bicycle", "bike"},
    ),
    "two_wheelers": (
        {"two wheeler", "two wheelers", "two wheeled vehicle", "two wheeled vehicles"},
        {"bicycle", "motorcycle", "scooter", "bike"},
    ),
    "emergency_vehicles": (
        {"emergency vehicle", "emergency vehicles"},
        {"ambulance", "police car", "fire engine", "fire truck"},
    ),
    "heavy_trucks": (
        {"heavy truck", "heavy trucks"},
        {"truck", "lorry"},
    ),
    "seats": (
        {
            "seat",
            "seats",
            "available seat",
            "available seats",
            "place to sit",
            "places to sit",
        },
        {"seat", "chair", "bench", "stool", "couch", "sofa"},
    ),
    "flowers": (
        {"flower", "flowers", "blooming flower", "blooming flowers"},
        {"flower", "rose", "blossom"},
    ),
    "play_structures": (
        {"play structure", "play structures", "playground equipment"},
        {"slide", "swing", "climbing frame", "playground equipment"},
    ),
    "passengers": (
        {"passenger", "passengers", "waiting passenger", "waiting passengers"},
        {"passenger", "commuter"},
    ),
    "customers": (
        {"customer", "customers", "diner", "diners"},
        {"customer", "diner"},
    ),
    "dining_tables": (
        {"table", "tables", "dining table", "dining tables"},
        {"table", "dining table", "coffee table"},
    ),
    "animals": (
        {"animal", "animals", "pet", "pets"},
        {"animal", "dog", "cat", "bird", "duck"},
    ),
    "trees": (
        {"tree", "trees"},
        {"tree", "palm tree"},
    ),
    "heavy_machinery": (
        {
            "heavy machinery",
            "piece of heavy machinery",
            "pieces of heavy machinery",
            "construction machinery",
        },
        {"excavator", "bulldozer", "crane", "forklift"},
    ),
    "workers": (
        {
            "worker",
            "workers",
            "construction worker",
            "construction workers",
            "workers wearing safety equipment",
        },
        {"worker", "construction worker"},
    ),
    "cars": (
        {"car", "cars", "automobile", "automobiles"},
        {"car", "automobile"},
    ),
    "watercraft": (
        {"watercraft", "small watercraft", "boat", "boats"},
        {"boat", "kayak", "canoe", "ship", "watercraft"},
    ),
    "birds": (
        {"bird", "birds"},
        {"bird", "duck"},
    ),
    "sun": (
        {"sun", "visible sun"},
        {"sun"},
    ),
    "moon": (
        {"moon", "visible moon"},
        {"moon"},
    ),
}

_CONCEPT_MEMBERS = {
    key: ({_canonical(x) for x in aliases}, {_canonical(x) for x in members})
    for key, (aliases, members) in _CONCEPT_MEMBERS_RAW.items()
}

_SCENE_FACTOR_RULES_RAW: dict[str, dict[str, Any]] = {
    "crowded_scene": {
        "aliases": {
            "crowded place",
            "crowded public place",
            "very crowded public place",
            "crowded area",
            "crowded crossing",
            "busy place",
        },
        "mode": "crowd_density",
        "groups": [set(_CONCEPT_MEMBERS_RAW["people"][1])],
    },
    "quiet_scene": {
        "aliases": {"quiet park", "peaceful park", "quiet area", "empty area"},
        "mode": "sparse_scene",
        "groups": [
            set(_CONCEPT_MEMBERS_RAW["people"][1]),
            set(_CONCEPT_MEMBERS_RAW["motor_vehicles"][1]),
        ],
    },
    "nearly_empty_dining_area": {
        "aliases": {"nearly empty dining area", "empty dining area"},
        "mode": "sparse_and_presence",
        "groups": [
            set(_CONCEPT_MEMBERS_RAW["people"][1]),
            set(_CONCEPT_MEMBERS_RAW["motor_vehicles"][1]),
            set(_CONCEPT_MEMBERS_RAW["seats"][1]) | set(_CONCEPT_MEMBERS_RAW["dining_tables"][1]),
        ],
    },
    "peaceful_waterfront": {
        "aliases": {
            "peaceful waterfront scene",
            "quiet waterfront",
            "peaceful waterfront",
        },
        "mode": "sparse_and_presence",
        "groups": [
            set(_CONCEPT_MEMBERS_RAW["people"][1]),
            set(_CONCEPT_MEMBERS_RAW["motor_vehicles"][1]),
            {"water", "sea", "river", "lake"} | set(_CONCEPT_MEMBERS_RAW["watercraft"][1]),
        ],
    },
    "heavy_traffic": {
        "aliases": {"heavy traffic", "busy traffic", "traffic congestion"},
        "mode": "heavy_traffic",
        "groups": [set(_CONCEPT_MEMBERS_RAW["motor_vehicles"][1])],
    },
    "family_recreation": {
        "aliases": {
            "family friendly recreational area",
            "family friendly park",
            "recreational area",
        },
        "mode": "presence_groups",
        "groups": [
            set(_CONCEPT_MEMBERS_RAW["children"][1]),
            set(_CONCEPT_MEMBERS_RAW["play_structures"][1]),
        ],
    },
    "public_transport_hub": {
        "aliases": {"public transport hub", "transport hub", "transit hub"},
        "mode": "presence_groups",
        "groups": [
            set(_CONCEPT_MEMBERS_RAW["transportation_units"][1]),
            set(_CONCEPT_MEMBERS_RAW["passengers"][1]),
        ],
    },
    "dining_area": {
        "aliases": {"dining area", "restaurant area", "food court"},
        "mode": "presence_groups",
        "groups": [
            set(_CONCEPT_MEMBERS_RAW["seats"][1]),
            set(_CONCEPT_MEMBERS_RAW["dining_tables"][1]),
        ],
    },
    "pet_friendly_path": {
        "aliases": {
            "pet friendly walking path",
            "pet friendly path",
            "animal friendly path",
        },
        "mode": "presence_groups",
        "groups": [set(_CONCEPT_MEMBERS_RAW["animals"][1])],
    },
    "construction_zone": {
        "aliases": {"construction zone", "construction site", "road works"},
        "mode": "presence_groups",
        "groups": [
            set(_CONCEPT_MEMBERS_RAW["heavy_machinery"][1]),
            set(_CONCEPT_MEMBERS_RAW["workers"][1]),
        ],
    },
    "waterfront": {
        "aliases": {"waterfront scene", "waterfront", "waterside area"},
        "mode": "presence_groups",
        "groups": [{"water", "sea", "river", "lake"} | set(_CONCEPT_MEMBERS_RAW["watercraft"][1])],
    },
}

_SCENE_FACTOR_RULES = {
    key: {
        **rule,
        "aliases": {_canonical(x) for x in rule["aliases"]},
        "groups": [{_canonical(x) for x in group} for group in rule["groups"]],
    }
    for key, rule in _SCENE_FACTOR_RULES_RAW.items()
}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _parse_number_words(text: str) -> int | None:
    words = _norm(text).split()
    if not words:
        return None
    total = current = 0
    used = False
    for word in words:
        if word == "and":
            continue
        if word in _NUMBER_SMALL:
            current += _NUMBER_SMALL[word]
            used = True
        elif word == "hundred":
            current = max(1, current) * 100
            used = True
        elif word == "thousand":
            total += max(1, current) * 1000
            current = 0
            used = True
        else:
            return None
    return total + current if used else None


@dataclass(frozen=True)
class QuantityConstraint:
    surface_quantity: str
    object_phrase: str
    minimum: float
    maximum: float | None
    representative: float
    confidence: str
    range_type: str
    quantity_mapping_method: str = "exact"
    mapped_quantity_phrase: str | None = None
    quantity_mapping_score: float = 1.0
    negated_quantity: bool = False


def _make_dnew(
    query: str,
    constraints: list[QuantityConstraint],
    object_threshold: float,
    quantity_threshold: float,
) -> dict[str, Any]:
    """A JSON-compatible snapshot of Q immediately before its object-label mapping."""
    return {
        "version": Q_PREPROCESSING_VERSION,
        "query": query,
        "preprocessing_parameters": {
            "object_match_threshold": object_threshold,
            "quantity_modifier_match_threshold": quantity_threshold,
        },
        "constraints": [asdict(item) for item in constraints],
    }


def _read_dnew(
    value: dict[str, Any], object_threshold: float, quantity_threshold: float
) -> tuple[str, list[QuantityConstraint], dict[str, Any] | None]:
    """Validate a reusable snapshot without re-running natural-language parsing."""
    expected = {"version", "query", "preprocessing_parameters", "constraints"}
    if (
        type(value.get("version")) is not int
        or value["version"] not in (1, Q_PREPROCESSING_VERSION)
        or not expected <= set(value)
        or set(value) - expected - {"scene_selector"}
    ):
        raise ValueError("Q dictionary must be a DNew snapshot from this version of the scorer")
    query = value["query"]
    if not isinstance(query, str) or not query.strip():
        raise ValueError("DNew.query must be a non-empty string")
    params = value["preprocessing_parameters"]
    if not isinstance(params, dict) or set(params) != {
        "object_match_threshold",
        "quantity_modifier_match_threshold",
    }:
        raise ValueError("DNew.preprocessing_parameters has an invalid format")
    if (
        type(params["object_match_threshold"]) not in (int, float)
        or type(params["quantity_modifier_match_threshold"]) not in (int, float)
        or params["object_match_threshold"] != object_threshold
        or params["quantity_modifier_match_threshold"] != quantity_threshold
    ):
        raise ValueError("DNew was created with different Q preprocessing thresholds")
    raw_constraints = value["constraints"]
    if not isinstance(raw_constraints, list):
        raise ValueError("DNew.constraints must be a list")
    names = {field.name for field in fields(QuantityConstraint)}
    constraints = []
    for row in raw_constraints:
        if not isinstance(row, dict) or set(row) != names:
            raise ValueError("DNew contains an invalid quantity-object constraint")
        if (
            not isinstance(row["surface_quantity"], str)
            or not isinstance(row["object_phrase"], str)
            or not row["object_phrase"].strip()
        ):
            raise ValueError("DNew contains an invalid quantity-object phrase")
        for name in ("minimum", "representative", "quantity_mapping_score"):
            if type(row[name]) not in (int, float) or not math.isfinite(row[name]):
                raise ValueError(f"DNew constraint has an invalid {name}")
        if row["maximum"] is not None and (
            type(row["maximum"]) not in (int, float) or not math.isfinite(row["maximum"])
        ):
            raise ValueError("DNew constraint has an invalid maximum")
        if row["minimum"] < 0 or (row["maximum"] is not None and row["maximum"] < row["minimum"]):
            raise ValueError("DNew constraint has an invalid quantity range")
        if type(row["negated_quantity"]) is not bool:
            raise ValueError("DNew constraint has an invalid negation flag")
        for name in ("confidence", "range_type", "quantity_mapping_method"):
            if not isinstance(row[name], str):
                raise ValueError(f"DNew constraint has an invalid {name}")
        if row["mapped_quantity_phrase"] is not None and not isinstance(
            row["mapped_quantity_phrase"], str
        ):
            raise ValueError("DNew constraint has an invalid mapped quantity phrase")
        constraints.append(QuantityConstraint(**row))
    selector = value.get("scene_selector")
    if selector is not None:
        if (
            not isinstance(selector, dict)
            or not {"config", "features", "selected"} <= set(selector)
            or set(selector) - {"config", "features", "selected", "evidence_pool", "interpretation"}
            or not isinstance(selector["config"], dict)
            or not isinstance(selector["features"], list)
            or not isinstance(selector["selected"], list)
        ):
            raise ValueError("DNew.scene_selector has an invalid format")
        report = selector.get("interpretation")
        if report is not None and (
            not isinstance(report, dict)
            or report.get("status") not in ("complete", "partial", "approximate")
            or not isinstance(report.get("selected_parts"), list)
            or not isinstance(report.get("skipped_parts"), list)
        ):
            raise ValueError("DNew.scene_selector has invalid interpretation metadata")
        feature_names = {field.name for field in fields(Feature)}
        if any(not isinstance(f, dict) or set(f) != feature_names for f in selector["features"]):
            raise ValueError("DNew.scene_selector has invalid features")
        if any(
            not isinstance(item, dict)
            or not {"label", "object_cosine", "supporting_feature"} <= set(item)
            or not isinstance(item["label"], str)
            or type(item["object_cosine"]) not in (int, float)
            or not isinstance(item["supporting_feature"], dict)
            for item in selector["selected"]
        ):
            raise ValueError("DNew.scene_selector has invalid selected labels")
        pool = selector.get("evidence_pool", [])
        if (
            not isinstance(pool, list)
            or any(
                not isinstance(group, list)
                or any(
                    not isinstance(item, dict)
                    or not {"label", "object_cosine"} <= set(item)
                    or set(item) - {"label", "object_cosine", "kind", "method"}
                    or (
                        "method" in item
                        and item["method"]
                        not in {"exact", "alias", "suffix", "embedding", "weather"}
                    )
                    or item.get("kind", "object") not in {"object", "weather"}
                    or not isinstance(item["label"], str)
                    or type(item["object_cosine"]) not in (int, float)
                    or not math.isfinite(item["object_cosine"])
                    for item in group
                )
                for group in pool
            )
            or ("evidence_pool" in selector and len(pool) != len(selector["features"]))
        ):
            raise ValueError("DNew.scene_selector has an invalid evidence pool")
    return query, constraints, selector


QUANTITY_GROUPS = (
    "none",
    "almost_none",
    "one",
    "two",
    "very_few",
    "few",
    "a_few",
    "some",
    "several",
    "multiple",
    "quite_a_few",
    "many",
    "a_lot",
    "very_many",
    "extremely_many",
    "dozen",
    "dozens",
    "hundreds",
)

FALLBACK_QUANTITY = "some"

DISPLAY_PREFERENCES = {
    "none": "no",
    "almost_none": "almost no",
    "one": "one",
    "two": "two",
    "very_few": "very few",
    "few": "few",
    "a_few": "a few",
    "some": "some",
    "several": "several",
    "many": "many",
    "very_many": "very many",
    "dozens": "dozens of",
}

CONFIDENCE_ORDER = {"high": 3, "medium": 2, "low": 1}

LABEL_CACHE_VERSION = 1

SCENE_FAMILIES = (
    "vegetation",
    "people",
    "vehicles",
    "animals",
    "water",
    "weather",
    "sky",
    "amenities",
    "activities",
    "landscape",
    "other",
)

RELATION_FAMILIES = {
    "human_count": "people",
    "road_vehicle_pce": "vehicles",
    "seat_capacity": "amenities",
    "celestial_object_count": "sky",
}
