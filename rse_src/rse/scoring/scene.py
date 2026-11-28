from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import threading
import time
from dataclasses import asdict, replace
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from rse.runtime import (
    configure_ultralytics,
    huggingface_cache,
    local_path,
    prepare_runtime,
)

from .common import (
    _NATURAL_OBJECT_ALIASES,
    LABEL_CACHE_VERSION,
    LOG,
    RELATION_FAMILIES,
    _canonical,
)
from .models import Candidate, Feature, Quantity
from .qwen_protocol import (
    SCENE_SCHEMA,
    InterpretationUnavailable,
    OutputValidationError,
    validate_schema,
)


def _normalized(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError("Embeddings must be a matrix of shape (N, dimension)")
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _extract_json_object(text: str) -> dict[str, Any]:
    """Find a balanced JSON object, even if the generator wrapped it in text."""
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[match.start() :])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    raise ValueError("The scene interpreter did not return a JSON object")


def load_quantities(path: str | Path) -> dict[str, Quantity]:
    """Load all usable reference entries, preserving distinct numeric ranges.

    Keys are internal identities, never choices presented to Qwen. Relative
    fractions need a reference population and cannot be scored as object counts.
    """
    quantities: dict[str, Quantity] = {}
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Bad JSON on quantity line {line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Quantity line {line_number} must be an object")
            if row.get("range_type") == "reference_relative":
                continue
            low, high = row.get("min_count"), row.get("max_count")
            if type(low) is not int or low < 0:
                continue
            if high is not None and (type(high) is not int or high < low):
                continue
            if any(
                not isinstance(row.get(k), str) or not row[k].strip()
                for k in ("phrase", "normalized_label")
            ):
                continue
            quantities[f"reference:{line_number}"] = Quantity(
                row["normalized_label"],
                row["phrase"],
                low,
                high,
                row.get("representative_count"),
                row.get("confidence", "low"),
                row.get("range_type", "unknown"),
            )
    if not quantities:
        raise ValueError("Quantity file has no usable count ranges")
    return quantities


QUANTITY_MODES = {
    "more": "Larger observed counts are more suitable; no numeric bounds.",
    "less": "Smaller observed counts are more suitable; no numeric bounds. "
    "Set require_presence=true only when the request also requires some to exist.",
    "range": "A stated numeric constraint: inclusive nonnegative integer min_count and "
    "max_count; null max_count means no upper bound. Preserve exact counts and inequalities.",
    "present": "Any positive observed count is suitable; no numeric bounds.",
    "absent": "Only zero observed count is suitable; no numeric bounds.",
}
MAX_SCENE_FEATURES = 8


def register_quantity_spec(value: Any, quantities: dict[str, Quantity]) -> str:
    """Validate a model-selected quantity operation; never infer a numeric cutoff."""
    if not isinstance(value, dict) or not isinstance(value.get("mode"), str):
        raise ValueError("quantity must be an object with a mode")
    mode = value["mode"]
    if mode not in QUANTITY_MODES:
        raise ValueError(f"Unknown quantity mode: {mode!r}")
    allowed = {"mode"}
    if mode == "range":
        allowed.update({"min_count", "max_count"})
    if mode == "less":
        allowed.add("require_presence")
    if set(value) - allowed:
        raise ValueError(
            f"quantity mode {mode!r} does not accept fields: {sorted(set(value) - allowed)}"
        )
    low = high = None
    presence = value.get("require_presence", False)
    if type(presence) is not bool:
        raise ValueError("require_presence must be a JSON boolean")
    if mode == "range":
        if not {"min_count", "max_count"} <= set(value):
            raise ValueError("range mode requires min_count and max_count")
        low, high = value["min_count"], value["max_count"]
        if (
            type(low) is not int
            or low < 0
            or (high is not None and (type(high) is not int or high < low))
        ):
            raise ValueError(
                "range requires nonnegative integer bounds, min<=max, or null upper bound"
            )
        phrase = (
            f"at least {low}"
            if high is None
            else str(low)
            if low == high
            else f"between {low} and {high}"
        )
        kind = "open_ended" if high is None else ("exact" if low == high else "bounded")
        representative = None if high is None else (low + high) // 2
    else:
        phrase = {
            "more": "many",
            "less": "few" if presence else "few or no",
            "present": "some",
            "absent": "no",
        }[mode]
        kind = mode
        representative = None
    canonical = {"mode": mode}
    if mode == "range":
        canonical.update(min_count=low, max_count=high)
    elif mode == "less":
        canonical["require_presence"] = presence
    key = "qwen:" + json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    quantities[key] = Quantity(
        "one" if mode == "range" and low == high == 1 else key,
        phrase,
        low,
        high,
        representative,
        "unspecified",
        kind,
        mode,
        presence,
    )
    LOG.info(
        "qwen.quantity.accepted %s",
        json.dumps(
            {
                "quantity_spec": canonical,
                "quantity_key": key,
                "scoring_quantity": asdict(quantities[key]),
            },
            ensure_ascii=False,
            allow_nan=False,
        ),
    )
    return key


def register_quantity_range(value: Any, quantities: dict[str, Quantity]) -> str:
    """Compatibility helper for explicit numeric callers, not Qwen output parsing."""
    if not isinstance(value, dict) or set(value) != {"min_count", "max_count"}:
        raise ValueError("quantity_range must contain min_count and max_count")
    return register_quantity_spec({"mode": "range", **value}, quantities)


def load_yoloe_labels(
    *, checkpoint: str | None = None, labels_path: str | None = None
) -> list[tuple[int, str]]:
    """Obtain the actual label IDs and names used by the YOLOE detector."""
    if bool(checkpoint) == bool(labels_path):
        raise ValueError("Supply exactly one of checkpoint or labels_path")
    if checkpoint:
        try:
            prepare_runtime()
            from ultralytics import YOLOE
        except ImportError as exc:
            raise RuntimeError("pip install -U ultralytics") from exc
        # The prompt-free checkpoint is the documented source of the built-in
        # 4,585-name vocabulary. Use the detector's checkpoint to match its class IDs.
        configure_ultralytics()
        mapping = YOLOE(str(local_path(checkpoint))).model.names
    else:
        p = Path(labels_path)  # type: ignore[arg-type]
        if p.suffix.lower() == ".json":
            mapping = json.loads(p.read_text(encoding="utf-8"))
        elif p.suffix.lower() in (".txt", ".list"):
            mapping = p.read_text(encoding="utf-8").splitlines()
        else:
            raise ValueError("Use a .json list/id-to-name mapping or a .txt file")

    if isinstance(mapping, list):
        labels = [(i, value) for i, value in enumerate(mapping)]
    elif isinstance(mapping, dict):
        labels = [(int(k), value) for k, value in mapping.items()]
        labels.sort()
    else:
        raise ValueError("YOLOE model.names must be a list or id-to-name mapping")
    if not labels or any(not isinstance(name, str) or not name.strip() for _, name in labels):
        raise ValueError("Missing or empty YOLOE class names")
    if len(set(i for i, _ in labels)) != len(labels):
        raise ValueError("Repeated label IDs")
    # Distinct IDs with the same name remain distinct YOLOE labels.
    return [(i, s.strip()) for i, s in labels]


def load_relations(path: str | Path, labels: Sequence[tuple[int, str]]) -> dict[int, str]:
    """Validate class identity; return comparable quantity groups by class ID.

    `relative_weight` is a within-group count conversion factor (e.g. a bus
    can correspond to several car equivalents). It is NOT scene relevance.
    Singleton groups give no cross-label diversity information.
    """
    by_id: dict[int, dict[str, Any]] = {}
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                label_id = row["label_id"]
                name = row["label"]
                group = row["comparison_group"]
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"Malformed relation line {line_number}") from exc
            if (
                not isinstance(label_id, int)
                or isinstance(label_id, bool)
                or not isinstance(name, str)
                or not isinstance(group, str)
                or not group.strip()
                or label_id in by_id
            ):
                raise ValueError(f"Invalid or duplicate relation ID on line {line_number}")
            by_id[label_id] = row

    groups: dict[int, str] = {}
    for label_id, name in labels:
        row = by_id.get(label_id)
        if row is None:
            raise ValueError(f"Relation file has no entry for label ID {label_id}: {name!r}")
        if row["label"].strip() != name:
            raise ValueError(
                f"Relation/checkpoint mismatch at ID {label_id}: {row['label']!r} != {name!r}"
            )
        groups[label_id] = row["comparison_group"]
    return groups


DEFAULT_CLASS_CATALOG = (
    Path(__file__).resolve().parents[2] / "data/reference/yoloe26_classes_no_weather.json"
)
WEATHER_OUTPUT_LABELS = ("cloudy/overcast", "foggy/hazy", "rain/storm", "snow/frosty", "sun/clear")


@lru_cache(maxsize=8)
def _read_class_catalog(path, mtime_ns, size):
    """Read the full classes field. Metadata and removed_classes are not classes."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    mapping = payload.get("classes", payload) if isinstance(payload, dict) else payload
    if isinstance(mapping, dict):
        rows = sorted((int(key), name) for key, name in mapping.items())
    elif isinstance(mapping, list):
        rows = list(enumerate(mapping))
    else:
        raise ValueError("Class catalog must contain a classes mapping or list")
    if not rows or any(not isinstance(name, str) or not name.strip() for _, name in rows):
        raise ValueError("Class catalog contains empty or invalid labels")
    if len({key for key, _ in rows}) != len(rows):
        raise ValueError("Class catalog contains duplicate numeric IDs")
    # Preserve original IDs, spelling, case and every class, including abstract ones.
    return tuple(rows)


def load_class_catalog(path=None):
    source = Path(path or DEFAULT_CLASS_CATALOG).resolve()
    stat = source.stat()
    return _read_class_catalog(str(source), stat.st_mtime_ns, stat.st_size)


def scene_output_schema(class_names):
    """Constrain generated names, without mutating the shared schema."""
    schema = copy.deepcopy(SCENE_SCHEMA)
    feature = schema["properties"]["parts"]["items"]["properties"]["alternatives"]["items"][
        "properties"
    ]["features"]["items"]
    feature["properties"]["object"] = {
        "type": "string",
        "enum": list(dict.fromkeys([*class_names, *WEATHER_OUTPUT_LABELS])),
    }
    return schema


def build_scene_prompt(query: str, quantities: dict[str, Quantity], *, class_names=None) -> str:
    """Include the entire catalog once; no semantic shortlist or class filtering."""
    names = (
        list(class_names) if class_names is not None else [name for _, name in load_class_catalog()]
    )
    if not names:
        raise ValueError("Cannot build Qwen prompt without classes")
    return (
        "Translate the whole query into object-count state preferences. Return JSON matching the schema. "
        "Choose feature.object ONLY by copying an exact label from YOLOE_CLASSES or WEATHER_CLASSES. "
        "YOLOE_CLASSES is the complete supplied vocabulary; do not invent labels or paraphrase class names. "
        "All listed classes are available. Do not filter classes by touchability, word type, or ambiguity. "
        "Choose the closest relevant class when the query uses a synonym or a more specific description. "
        "Split conditions and abstract phrases into parts, quoting their original text when possible. "
        "Preserve every explicitly mentioned entity, including entities after under, with, near, beside, "
        "behind and other relations. If a relation cannot be represented, keep its entities as separate features. "
        "Do not represent a multi-object sentence using only its first object. "
        "For each part return one to five ranked alternatives, best first; each replaces the same condition. "
        "Use one alternative for a clear condition. For abstract requests choose relevant classes as proxies. "
        "Preserve modifiers, negation and numeric limits where representable by the vocabulary. "
        "Set kind=explicit for direct conditions and kind=scene for inferred proxies. "
        "Interpret parts jointly; do not add unrelated background classes. "
        "Use more/less only when increasing/decreasing counts represents the requested preference. "
        "Use a small range for a few/few; do not interpret a few as more. "
        "Use absent for no/without, and present for presence. Treat a/an as presence unless exactly one is requested. "
        "Keep output compact: at most eight distinct features, prioritizing explicit entities. "
        "Ignore time expressions and model numbers when assigning object counts. "
        "For weather use the matching WEATHER_CLASSES label with present/absent; these are separate Boolean channels. "
        "Ranges have inclusive nonnegative integer bounds; equal bounds mean exact count and null upper bound means infinity. "
        "For less, require_presence says whether zero is excluded.\n"
        "YOLOE_CLASS_COUNT=" + str(len(names)) + "\n"
        "YOLOE_CLASSES=" + json.dumps(names, ensure_ascii=False, separators=(",", ":")) + "\n"
        "WEATHER_CLASSES=" + json.dumps(WEATHER_OUTPUT_LABELS, separators=(",", ":")) + "\n"
        # Pass the enum to the decoder separately to avoid duplicating the label catalog in the prompt.
        "OUTPUT_SCHEMA=" + json.dumps(SCENE_SCHEMA, separators=(",", ":")) + "\n"
        "USER_QUERY=" + json.dumps(query, ensure_ascii=False)
    )


def scene_prompt_fingerprint():
    return hashlib.sha256(build_scene_prompt("", {}).encode("utf-8")).hexdigest()


def _validate_query_parts(query: str, parts: Any, feature_count: int) -> list[list[dict[str, Any]]]:
    """Check quoted phrase coverage and links; this does not prove proxy semantics."""
    if not isinstance(parts, list) or not parts or len(parts) > 32:
        raise ValueError("query_parts must be a nonempty array of at most 32 phrase mappings")

    def tokens(text):
        return re.findall(r"\w+", text.casefold())

    query_tokens = tokens(query)
    covered: set[int] = set()
    sources: list[list[dict[str, Any]]] = [[] for _ in range(feature_count)]
    normalized_parts = []
    for index, part in enumerate(parts):
        if not isinstance(part, dict):
            raise ValueError(f"query_parts[{index}] must be an object")
        text, kind = part.get("text"), part.get("kind")
        if not isinstance(text, str) or not text.strip() or kind not in ("explicit", "scene"):
            raise ValueError(f"query_parts[{index}] needs quoted text and kind explicit/scene")
        phrase = tokens(text)
        positions = [
            i
            for i in range(len(query_tokens) - len(phrase) + 1)
            if phrase and query_tokens[i : i + len(phrase)] == phrase
        ]
        if not positions:
            raise ValueError(f"query_parts[{index}].text is not a phrase in USER_QUERY: {text!r}")
        for start in positions:
            covered.update(range(start, start + len(phrase)))
        explanation = part.get("interpretation")
        if not isinstance(explanation, str) or not explanation.strip():
            # Annotation is not scoring evidence. Do not regenerate otherwise valid
            # features, invent an explanation, or turn its absence into HTTP 500.
            LOG.info(
                "qwen.query_parts.annotation_missing index=%d text=%r value_type=%s action=accept_without_annotation",
                index,
                text,
                type(explanation).__name__,
            )
            explanation = ""
            explanation_status = "not_provided"
        else:
            explanation = explanation.strip()
            explanation_status = "provided"
        indices = part.get("feature_indices")
        if (
            not isinstance(indices, list)
            or not indices
            or any(type(i) is not int or not 0 <= i < feature_count for i in indices)
        ):
            raise ValueError(f"query_parts[{index}].feature_indices must link to existing features")
        source = {
            "text": text,
            "kind": kind,
            "interpretation": explanation,
            "interpretation_status": explanation_status,
        }
        normalized_parts.append({**source, "feature_indices": sorted(set(indices))})
        for i in sorted(set(indices)):
            sources[i].append(dict(source))
    # Only grammatical/request wrappers may be absent. Negations, quantities,
    # adjectives, nouns and time/location qualifiers must remain represented.
    wrappers = {
        "a",
        "an",
        "the",
        "with",
        "and",
        "or",
        "but",
        "find",
        "show",
        "me",
        "please",
        "have",
        "has",
        "is",
        "are",
        "there",
        "i",
        "want",
    }
    missing = [t for i, t in enumerate(query_tokens) if i not in covered and t not in wrappers]
    if missing:
        raise ValueError("query_parts omitted query terms: " + ", ".join(missing))
    if any(not rows for rows in sources):
        raise ValueError("Every feature must be linked to at least one query part")
    LOG.info("qwen.query_parts.accepted %s", json.dumps(normalized_parts, ensure_ascii=False))
    return sources


class InterpretedFeatures(list):
    def __init__(self, values, interpretation, validation_data=None):
        super().__init__(values)
        self.interpretation = interpretation
        self.validation_data = validation_data


def _repair_quantity(value):
    """Return a small, computable quantity spec; never evaluate user code."""
    if not isinstance(value, dict) or not isinstance(value.get("mode"), str):
        return {"mode": "present"}
    mode = value["mode"].strip().lower()
    if mode in {"present", "absent", "more"}:
        return {"mode": mode}
    if mode == "less":
        return {"mode": mode, "require_presence": value.get("require_presence") is True}
    if mode == "range":
        try:

            def bound(x):
                if isinstance(x, bool):
                    raise ValueError("Boolean count")
                number = float(x)
                if not math.isfinite(number):
                    raise ValueError("Nonfinite count")
                return max(0, int(number))

            low = bound(value.get("min_count", 0))
            high = None if value.get("max_count") is None else bound(value["max_count"])
            if high is not None and low > high:
                low, high = high, low
            return {"mode": "range", "min_count": low, "max_count": high}
        except (TypeError, ValueError, OverflowError):
            pass
    return {"mode": "present"}


def _merge_features(previous, incoming, quantities, skipped):
    result = list(previous)
    for feature in incoming:
        index = next(
            (
                i
                for i, old in enumerate(result)
                if _canonical(old.object_hint) == _canonical(feature.object_hint)
            ),
            None,
        )
        if index is None:
            if len(result) < MAX_SCENE_FEATURES:
                result.append(feature)
            else:
                skipped.append({"text": feature.object_hint, "reason": "feature_limit"})
            continue
        old = result[index]
        first, second = old.quantity_spec, feature.quantity_spec
        spec = first
        if first != second:

            def interval(q):
                if q["mode"] == "range":
                    return q["min_count"], q["max_count"]
                if q["mode"] == "present":
                    return 1, None
                if q["mode"] == "absent":
                    return 0, 0
                return None

            left, right = interval(first), interval(second)
            if left is not None and right is not None:
                low = max(left[0], right[0])
                highs = [n for n in (left[1], right[1]) if n is not None]
                high = min(highs) if highs else None
                if high is None or low <= high:
                    spec = {"mode": "range", "min_count": low, "max_count": high}
                else:
                    skipped.append({"text": feature.object_hint, "reason": "conflict_kept_first"})
            else:
                skipped.append({"text": feature.object_hint, "reason": "conflict_kept_first"})
        key = register_quantity_spec(spec, quantities)
        result[index] = replace(
            old,
            quantity=key,
            quantity_spec=spec,
            description=_output_phrase(quantities[key], old.object_hint),
            inferred_quantity_range={"min_count": spec["min_count"], "max_count": spec["max_count"]}
            if spec["mode"] == "range"
            else None,
            source_parts=(old.source_parts or []) + (feature.source_parts or []),
        )
    return result


def interpret_query(
    query, quantities, generator, *, max_repairs=None, post_validate=None, class_names=None
):
    """One model call; salvage individual features, then fall back to the query.

    Source text/kind are provenance, not rejection gates. The original numeric
    parser intentionally does not overrule the model in this availability policy.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a nonempty string")
    names = (
        list(class_names) if class_names is not None else [name for _, name in load_class_catalog()]
    )
    prompt = build_scene_prompt(query, quantities, class_names=names)
    schema = scene_output_schema(names)
    messages = [
        {
            "role": "system",
            "content": "Select exact class names from the supplied catalog. Preserve all explicitly mentioned entities. Return only complete JSON.",
        },
        {"role": "user", "content": prompt},
    ]
    LOG.info(
        "qwen.prompt classes=%d weather_channels=%d chars=%d sha256=%s",
        len(names),
        len(WEATHER_OUTPUT_LABELS),
        len(prompt),
        hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    )
    skipped, choices, repairs, features = [], [], [], []
    validation_data = None
    try:
        chat = getattr(type(generator), "generate_messages", None)
        if isinstance(generator, QwenGenerator):
            output = generator.generate_messages(messages, schema=schema)
        else:
            # Injected/custom generators keep their existing one-argument API.
            output = (
                generator.generate_messages(messages)
                if callable(chat)
                else generator(messages[1]["content"])
            )
        LOG.info("qwen.interpret.raw attempt=1 response=%s", output)
        obj = output if isinstance(output, dict) else _extract_json_object(output)
        parts = obj.get("parts", [])
        if not isinstance(parts, list):
            parts = []
    except Exception as exc:
        LOG.warning("qwen.interpret.fallback error=%s", exc)
        parts = []
        skipped.append({"text": query, "reason": "generation_or_json_failed"})
    if len(parts) > 32:
        skipped.append({"text": query, "reason": "part_limit"})
    working = dict(quantities)
    for index, part in enumerate(parts[:32]):
        if not isinstance(part, dict):
            skipped.append({"text": "", "reason": "invalid_part"})
            continue
        text = part.get("text")
        text = text if isinstance(text, str) and text.strip() else query
        kind = part.get("kind") if part.get("kind") in ("explicit", "scene") else "explicit"
        alternatives = part.get("alternatives")
        if not isinstance(alternatives, list):
            alternatives = [{"features": part.get("features")}]
        if len(alternatives) > 5:
            repairs.append({"text": text, "reason": "alternatives_truncated"})
        selected = False
        for number, alternative in enumerate(alternatives[:5]):
            rows = alternative.get("features") if isinstance(alternative, dict) else None
            if not isinstance(rows, list):
                continue
            trial = dict(working)
            incoming, local_skipped, local_repairs = [], [], []
            for row in rows:
                hint = row.get("object") if isinstance(row, dict) else None
                if not isinstance(hint, str) or not hint.strip():
                    local_skipped.append({"text": text, "reason": "invalid_feature"})
                    continue
                hint = hint.strip()
                spec = _repair_quantity(row.get("quantity"))
                if spec != row.get("quantity"):
                    local_repairs.append({"text": hint, "reason": "quantity_repaired"})
                key = register_quantity_spec(spec, trial)
                incoming.append(
                    Feature(
                        hint,
                        key,
                        _output_phrase(trial[key], hint),
                        1.0,
                        kind == "explicit",
                        "other",
                        {"min_count": spec["min_count"], "max_count": spec["max_count"]}
                        if spec["mode"] == "range"
                        else None,
                        [{"text": text, "kind": kind, "interpretation_status": "approximate"}],
                        spec,
                    )
                )
            if not incoming:
                continue
            trial_features = _merge_features(features, incoming, trial, local_skipped)
            try:
                data = (
                    post_validate(trial_features, trial, json.dumps({"parts": [part]}), True)
                    if post_validate
                    else None
                )
            except OutputValidationError as exc:
                LOG.info(
                    "qwen.alternative.rejected part=%d alternative=%d error=%s",
                    index,
                    number,
                    exc.detail,
                )
                continue
            features, working, validation_data = trial_features, trial, data
            skipped.extend(local_skipped)
            repairs.extend(local_repairs)
            choices.append({"text": text, "alternative": number + 1, "mapping": "best_available"})
            selected = True
            break
        if not selected:
            skipped.append({"text": text, "reason": "no_usable_alternative"})
    if not features:
        spec = {"mode": "present"}
        key = register_quantity_spec(spec, working)
        features = [
            Feature(
                query.strip(),
                key,
                _output_phrase(working[key], query.strip()),
                1.0,
                True,
                "other",
                None,
                [{"text": query, "kind": "explicit"}],
                spec,
            )
        ]
        validation_data = (
            post_validate(features, working, json.dumps({"parts": []}), True)
            if post_validate
            else None
        )
        choices.append({"text": query, "alternative": 0, "mapping": "whole_query_fallback"})
        skipped.append({"text": query, "reason": "whole_query_fallback"})
    used = {f.quantity for f in features}
    quantities.clear()
    quantities.update({key: working[key] for key in used})
    report = {
        "status": "partial" if skipped else "approximate",
        "approximate": True,
        "policy": "best_available_v1",
        "selected_parts": choices,
        "skipped_parts": skipped,
        "repairs": repairs,
    }
    LOG.info("qwen.interpret.selection %s", json.dumps(report, ensure_ascii=False))
    return InterpretedFeatures(features, report, validation_data)


def _interpret_query_once(query, quantities, generator):
    original_keys = set(quantities)
    output = generator(build_scene_prompt(query, quantities))

    def unique_pairs(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise OutputValidationError("DUPLICATE_KEY", "$", f"Repeated JSON key: {key}")
            value[key] = item
        return value

    try:
        obj = json.loads(
            output,
            object_pairs_hook=unique_pairs,
            parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Non-finite JSON number")),
        )
    except (ValueError, TypeError) as exc:
        if isinstance(exc, OutputValidationError):
            raise
        raise OutputValidationError(
            "INVALID_JSON", "$", "Return one complete JSON object: " + str(exc)
        ) from exc
    validate_schema(obj)
    parts, flat = [], []
    for i, part in enumerate(obj["parts"]):
        indices = []
        for j, row in enumerate(part["features"]):
            hint = row["object"].strip()
            if not hint:
                raise OutputValidationError(
                    "EMPTY_OBJECT", f"$.parts[{i}].features[{j}].object", "Object must not be blank"
                )
            try:
                key = register_quantity_spec(row["quantity"], quantities)
            except ValueError as exc:
                raise OutputValidationError(
                    "INVALID_QUANTITY", f"$.parts[{i}].features[{j}].quantity", str(exc)
                ) from exc
            indices.append(len(flat))
            flat.append((hint, key, row["quantity"], part["kind"] == "explicit"))
        parts.append({"text": part["text"], "kind": part["kind"], "feature_indices": indices})
    try:
        sources = _validate_query_parts(query, parts, len(flat))
    except ValueError as exc:
        raise OutputValidationError("QUERY_COVERAGE", "$.parts", str(exc)) from exc
    # Group identical object hints. Shared features have one scoring contribution.
    grouped = {}
    for index, row in enumerate(flat):
        grouped.setdefault(row[0].casefold(), []).append((row, sources[index]))
    features = []
    for rows in grouped.values():
        direct = [item for item in rows if item[0][3]]
        selected = direct or rows
        keys = {row[1] for row, _ in selected}
        if len(keys) > 1:
            raise OutputValidationError(
                "CONFLICTING_OBJECT_CONDITIONS",
                "$.parts",
                "Combine compatible conditions into one quantity for object "
                + selected[0][0][0]
                + "; preserve direct constraints",
            )
        hint, key, spec, explicit = selected[0][0]
        source_parts = []
        for _, source in rows:
            for part in source:
                if part not in source_parts:
                    source_parts.append(part)
        features.append(
            Feature(
                hint,
                key,
                _output_phrase(quantities[key], hint),
                1.0 if explicit else 0.5,
                explicit,
                "other",
                {"min_count": spec["min_count"], "max_count": spec["max_count"]}
                if spec["mode"] == "range"
                else None,
                source_parts,
                dict(spec),
            )
        )
    if len(features) > MAX_SCENE_FEATURES:
        raise OutputValidationError(
            "TOO_MANY_FEATURES", "$.parts", f"Use at most {MAX_SCENE_FEATURES} distinct objects"
        )
    used = {f.quantity for f in features}
    for key in list(quantities):
        if key not in used and key not in original_keys:
            del quantities[key]
    return features


class QwenGenerator:
    """Lazy local Transformers backend. Inject a callable instead for testing."""

    def __init__(self, model_name: str = "Qwen/Qwen3-4B-Instruct-2507"):
        try:
            prepare_runtime()
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("pip install -U torch transformers") from exc
        started = time.perf_counter()
        LOG.info("qwen.load.start model=%s", model_name)
        self._generation_lock = threading.Lock()
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=huggingface_cache())
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype="auto", device_map="auto", cache_dir=huggingface_cache()
        )
        self.model.eval()
        LOG.info(
            "qwen.load.done model=%s device=%s device_map=%s parameter_devices=%s elapsed=%.3fs",
            model_name,
            self.model.device,
            getattr(self.model, "hf_device_map", None),
            {str(p.device) for p in self.model.parameters()},
            time.perf_counter() - started,
        )

    def __call__(self, prompt: str) -> str:
        return self.generate_messages([{"role": "user", "content": prompt}])

    def generate_messages(self, messages, *, schema=None) -> str:
        # Each request owns its conversation and each generation owns its grammar.
        with self._generation_lock:
            return self._generate_messages(messages, schema=schema)

    def _generate_messages(self, messages, schema=None) -> str:
        try:
            from lmformatenforcer import JsonSchemaParser
            from lmformatenforcer.integrations.transformers import (
                build_transformers_prefix_allowed_tokens_fn,
            )
        except ImportError as exc:
            raise InterpretationUnavailable(
                "Install lm-format-enforcer from requirements.txt"
            ) from exc
        prefix_function = build_transformers_prefix_allowed_tokens_fn(
            self.tokenizer,
            JsonSchemaParser(
                scene_output_schema([name for _, name in load_class_catalog()])
                if schema is None
                else schema
            ),
        )
        # Recent Transformers versions may return BatchEncoding here, while
        # others return a tensor. Render the template first, then explicitly
        # obtain input_ids and attention_mask for generate(**model_inputs).
        rendered = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        model_inputs = self.tokenizer(
            rendered,
            return_tensors="pt",
            add_special_tokens=False,
            truncation=False,
        ).to(self.model.device)
        context_limit = getattr(self.model.config, "max_position_embeddings", None)
        if context_limit and model_inputs["input_ids"].shape[-1] + 2000 > context_limit:
            raise InterpretationUnavailable(
                f"Full catalog requires {model_inputs['input_ids'].shape[-1]} input tokens + 2000 output tokens; "
                f"model context limit is {context_limit}. Catalog was not truncated."
            )
        LOG.info(
            "qwen.generate.start input_tokens=%d max_new_tokens=2000",
            model_inputs["input_ids"].shape[-1],
        )
        started = time.perf_counter()
        with self.torch.inference_mode():
            ids = self.model.generate(
                **model_inputs,
                max_new_tokens=2000,
                do_sample=False,
                prefix_allowed_tokens_fn=prefix_function,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        prompt_length = model_inputs["input_ids"].shape[-1]
        response = self.tokenizer.decode(ids[0, prompt_length:], skip_special_tokens=True)
        LOG.info(
            "qwen.generate.done output_tokens=%d elapsed=%.3fs response=%s",
            ids.shape[-1] - prompt_length,
            time.perf_counter() - started,
            response[:2000],
        )
        return response


def _check_label_cache(
    cache_path: Path, labels: list[tuple[int, str]], model_name: str, dimension: int
) -> np.ndarray | None:
    if not cache_path.is_file():
        return None
    try:
        with np.load(cache_path, allow_pickle=False) as saved:
            metadata = json.loads(str(saved["metadata"].item()))
            metadata_expected = {
                "version": LABEL_CACHE_VERSION,
                "labels": [[i, name] for i, name in labels],
                "model": model_name,
                "dimension": dimension,
            }
            if metadata != metadata_expected:
                return None
            matrix = saved["embeddings"]
            if matrix.shape != (len(labels), dimension) or not np.isfinite(matrix).all():
                return None
            return _normalized(matrix)
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def get_label_embeddings(
    model: Any,
    model_name: str,
    labels: list[tuple[int, str]],
    cache_path: str | Path | None = None,
) -> np.ndarray:
    dim = model.get_sentence_embedding_dimension()
    if not isinstance(dim, int) or dim <= 0:
        raise ValueError("Embedding model did not report its output dimension")
    path = Path(cache_path) if cache_path else None
    if path:
        cached = _check_label_cache(path, labels, model_name, dim)
        if cached is not None:
            LOG.info("selector.embeddings cache_hit path=%s labels=%d", path, len(labels))
            return cached
    LOG.info("selector.embeddings.build labels=%d cache=%s", len(labels), path)
    started = time.perf_counter()
    matrix = _normalized(
        model.encode(
            [s for _, s in labels],
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
    )
    if matrix.shape != (len(labels), dim):
        raise ValueError("Unexpected label embedding dimensions")
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "version": LABEL_CACHE_VERSION,
            "labels": [[i, name] for i, name in labels],
            "model": model_name,
            "dimension": dim,
        }
        # A temporary file followed by a rename prevents a partial cache.
        temp_path = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(temp_path, metadata=json.dumps(metadata), embeddings=matrix)
        temp_path.replace(path)
    LOG.info(
        "selector.embeddings.ready shape=%s elapsed=%.3fs",
        matrix.shape,
        time.perf_counter() - started,
    )
    return matrix


def _word_normalize(text: str) -> str:
    text = re.sub(r"[^a-z0-9 ]+", " ", text.lower()).strip()
    terms = []
    for word in text.split():
        if word.endswith("ies") and len(word) > 4:
            word = word[:-3] + "y"
        elif word.endswith("s") and not word.endswith(("ss", "us")) and len(word) > 3:
            word = word[:-1]
        terms.append(word)
    return " ".join(terms)


def _output_phrase(quantity: Quantity, label: str) -> str:
    # Keep exact YOLO class spelling in `label`; inflect only the display text.
    if quantity.normalized_label == "one":
        return f"{quantity.phrase} {label}"
    words = label.split()
    last = words[-1]
    irregular = {
        "person": "people",
        "child": "children",
        "man": "men",
        "woman": "women",
        "mouse": "mice",
        "foot": "feet",
    }
    uncountable = {"grass", "water", "traffic", "rain", "snow", "furniture"}
    lower = last.lower()
    if lower in irregular:
        plural = irregular[lower]
    elif lower in uncountable or lower.endswith("s") and lower != "bus":
        plural = last
    elif lower.endswith("y") and len(last) > 1 and lower[-2] not in "aeiou":
        plural = last[:-1] + "ies"
    elif lower.endswith(("s", "x", "z", "ch", "sh")):
        plural = last + "es"
    else:
        plural = last + "s"
    return f"{quantity.phrase} {' '.join(words[:-1] + [plural])}"


def direct_label_index(hint, labels):
    """Exact, natural alias, then longest right-edge noun; independent of cosine."""
    lookup = {_canonical(label): i for i, (_, label) in enumerate(labels)}
    noun = _canonical(hint)
    if noun in lookup:
        return lookup[noun]
    words = noun.split()
    for width in range(len(words), 0, -1):
        suffix = " ".join(words[-width:])
        alias = _NATURAL_OBJECT_ALIASES.get(suffix)
        if alias in lookup:
            return lookup[alias]
        if suffix in lookup:
            return lookup[suffix]
    return None


def generate_candidates(
    model,
    features,
    quantities,
    labels,
    label_embeddings,
    *,
    max_labels_per_feature=20,
    min_object_cosine=0.16,
    relation_groups=None,
):
    """One best label per feature. Old shortlist/threshold args are compatibility-only.

    Semantic failures fall back to lexical matching over the full vocabulary.
    No label is rejected just because its nearest-neighbour score is low.
    """
    if not labels:
        raise ValueError("No labels available for query mapping")
    candidates = []
    for i, feature in enumerate(features):
        best = direct_label_index(feature.object_hint, labels)
        score, method = 1.0, "direct"
        if best is None:
            sims = None
            if model is not None and label_embeddings is not None:
                try:
                    vector = _normalized(
                        model.encode(
                            [feature.object_hint], prompt_name="query", convert_to_numpy=True
                        )
                    )
                    sims = (vector @ label_embeddings.T)[0]
                    if sims.shape != (len(labels),) or not np.isfinite(sims).all():
                        raise ValueError("Invalid embedding similarities")
                except Exception as exc:
                    LOG.warning(
                        "selector.semantic.fallback object=%r error=%s", feature.object_hint, exc
                    )
                    sims = None
            if sims is not None:
                best = int(np.argmax(sims))
                score, method = float(sims[best]), "semantic_nearest"
            else:
                noun = _canonical(feature.object_hint)
                scores = [
                    SequenceMatcher(None, noun, _canonical(label)).ratio() for _, label in labels
                ]
                best = max(range(len(labels)), key=lambda j: scores[j])
                score, method = scores[best], "lexical_nearest"
        label_id, label = labels[best]
        q = quantities[feature.quantity]
        candidates.append(
            Candidate(
                label_id,
                label,
                i,
                q,
                round(score, 6),
                round(score, 6),
                1.0,
                _output_phrase(q, label),
                (relation_groups or {}).get(label_id, ""),
            )
        )
        LOG.info(
            "selector.mapping object=%r label=%r method=%s score=%.6f",
            feature.object_hint,
            label,
            method,
            score,
        )
    return candidates


def select_k(
    candidates: Sequence[Candidate],
    features: Sequence[Feature],
    k: int,
    *,
    temperature: float = 0.12,
    seed: int = 42,
    deterministic: bool = False,
) -> list[dict[str, Any]]:
    """Select K distinct class IDs via sequential softmax without replacement.

    The probability column is the conditional sampling probability at that
    selection step. It is NOT a probability that an object exists in an image.
    """
    if k < 0 or temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("k must be nonnegative and temperature finite, positive")
    if not candidates or k == 0:
        return []
    rng = np.random.default_rng(seed)
    seen_labels: set[int] = set()
    covered_features: set[int] = set()
    covered_families: set[str] = set()
    covered_comparison_groups: set[str] = set()
    result: list[dict[str, Any]] = []
    for _ in range(min(k, len({c.label_id for c in candidates}))):
        # Each label gets ONE probability, even if several features retrieved it.
        best_by_label: dict[int, tuple[Candidate, float]] = {}
        for c in candidates:
            if c.label_id in seen_labels:
                continue
            feature = features[c.feature_index]
            family = feature.family
            score = c.relevance
            score += 0.16 * feature.weight if c.feature_index not in covered_features else -0.16
            if family != "other":
                score += 0.32 * feature.weight if family not in covered_families else -0.13
            # The JSONL comparison groups represent count comparability, not
            # scene families. Penalize selecting another member of the few
            # curated groups; singleton groups have no such meaning.
            if (
                c.comparison_group in RELATION_FAMILIES
                and c.comparison_group in covered_comparison_groups
            ):
                score -= 0.14 if not feature.explicit else 0.06
            prev = best_by_label.get(c.label_id)
            if prev is None or score > prev[1]:
                best_by_label[c.label_id] = (c, score)
        viable = [best_by_label[i][0] for i in sorted(best_by_label)]
        if not viable:
            break
        scores = np.array([best_by_label[c.label_id][1] for c in viable], dtype=np.float64)
        logits = (scores - scores.max()) / temperature
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum()
        selected = (
            int(np.argmax(probabilities))
            if deterministic
            else int(rng.choice(len(viable), p=probabilities))
        )
        choice = viable[selected]
        result.append(
            {
                "rank": len(result) + 1,
                "label_id": choice.label_id,
                "label": choice.label,
                "scene_family": features[choice.feature_index].family,
                "comparison_group": choice.comparison_group,
                "noun_phrase": choice.output_phrase,
                "quantity": asdict(choice.quantity),
                "supporting_feature": asdict(features[choice.feature_index]),
                "relevance_score": choice.relevance,
                "sampling_probability_at_step": round(float(probabilities[selected]), 6),
                "object_cosine": choice.object_similarity,
                "phrase_cosine": choice.phrase_similarity,
            }
        )
        seen_labels.add(choice.label_id)
        covered_features.add(choice.feature_index)
        covered_families.add(features[choice.feature_index].family)
        covered_comparison_groups.add(choice.comparison_group)
    return result


def choose_scene_labels(
    query: str,
    k: int,
    quantity_file: str | Path,
    *,
    checkpoint: str | None = None,
    labels_path: str | None = None,
    relations_path: str | Path | None = None,
    generator: Callable[[str], str] | None = None,
    generator_name: str = "Qwen/Qwen3-4B-Instruct-2507",
    embedding_model: Any = None,
    embedding_name: str = "Qwen/Qwen3-Embedding-0.6B",
    cache_path: str | Path | None = "yoloe26_label_embeddings.npz",
    max_labels_per_feature: int = 20,
    temperature: float = 0.12,
    seed: int = 42,
    deterministic: bool = False,
) -> dict[str, Any]:
    """Return up to K eligible unique YOLOE labels and provenance."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a nonempty string")
    quantities: dict[str, Quantity] = {}  # Qwen bounds; quantity_file kept for API compatibility.
    labels = load_yoloe_labels(checkpoint=checkpoint, labels_path=labels_path)
    relation_groups = load_relations(relations_path, labels) if relations_path else {}
    if k < 0 or k > len(labels):
        raise ValueError(f"k must be between 0 and {len(labels)}")
    if k == 0:
        return {
            "query": query,
            "number_of_yoloe_labels": len(labels),
            "inferred_features": [],
            "selected": [],
        }
    if generator is None:
        try:
            generator = QwenGenerator(generator_name)
        except Exception as exc:
            LOG.warning("selector.generator.unavailable error=%s", exc)

            def generator(_):
                return "{}"

    matrix = None
    try:
        if embedding_model is None:
            from sentence_transformers import SentenceTransformer

            embedding_model = SentenceTransformer(embedding_name, cache_folder=huggingface_cache())
        matrix = get_label_embeddings(embedding_model, embedding_name, labels, cache_path)
    except Exception as exc:
        LOG.warning("selector.embeddings.unavailable error=%s", exc)
        embedding_model = None

    def validate_selection(features, working, raw, relaxed):
        return generate_candidates(
            embedding_model, features, working, labels, matrix, relation_groups=relation_groups
        )

    features = interpret_query(query, quantities, generator, post_validate=validate_selection)
    candidates = features.validation_data
    selected = select_k(
        candidates,
        features,
        min(k, len({c.label_id for c in candidates})),
        temperature=temperature,
        seed=seed,
        deterministic=deterministic,
    )
    return {
        "query": query,
        "number_of_yoloe_labels": len(labels),
        "embedding_model": embedding_name,
        "inferred_features": [asdict(f) for f in features],
        "interpretation": features.interpretation,
        "selected": selected,
    }
