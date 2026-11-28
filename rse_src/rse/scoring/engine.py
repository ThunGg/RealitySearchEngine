from __future__ import annotations

import math
import re
import time
from dataclasses import asdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from rse.config import QueryThresholds
from rse.runtime import huggingface_cache

from .common import (
    _CONCEPT_MEMBERS,
    _DENSITY_RANGE_TYPES,
    _IRREGULAR_PLURAL,
    _NATURAL_OBJECT_ALIASES,
    _NATURAL_QUANTITY_ALIASES,
    _NEGATION_PREFIX_RE,
    _NEGATION_WORDS,
    _NUMBER_SMALL,
    _SCENE_CONTAINER_NOUNS,
    _SCENE_FACTOR_RULES,
    _STOP_AFTER_OBJECT,
    ANY_NO,
    ANY_VALUE,
    ANY_VALUES,
    ANY_YES,
    LOG,
    SCENE_EMBEDDING_MODEL,
    SCENE_GENERATOR_MODEL,
    QuantityConstraint,
    _canonical,
    _load_jsonl,
    _make_dnew,
    _norm,
    _parse_number_words,
    _read_dnew,
)
from .coverage import ROUTING_POLICY_VERSION, assess_query_coverage, strip_request_wrapper
from .qwen_protocol import InterpretationFailed, InterpretationUnavailable
from .scene import (
    Candidate,
    Feature,
    QwenGenerator,
    generate_candidates,
    get_label_embeddings,
    interpret_query,
    load_yoloe_labels,
    register_quantity_spec,
    scene_prompt_fingerprint,
    select_k,
)

_WEATHER_ALIASES = {
    "cloudy/overcast": ("cloudy", "overcast", "cloud", "clouds"),
    "foggy/hazy": ("foggy", "hazy", "fog", "haze", "mist", "misty"),
    "rain/storm": ("rain", "rainy", "raining", "storm", "stormy", "rainfall"),
    "snow/frosty": ("snow", "snowy", "snowing", "frost", "frosty"),
    "sun/clear": ("sun", "sunny", "sunshine", "clear", "clear sky"),
}


def _weather_label(text):
    text = " " + _canonical(text) + " "
    return next(
        (
            label
            for label, aliases in _WEATHER_ALIASES.items()
            if any(" " + _canonical(alias) + " " in text for alias in aliases)
        ),
        None,
    )


class _SemanticMappingUnavailable(RuntimeError):
    pass


class QuantitySimilarityScorer:
    def __init__(
        self,
        relations_path: Path,
        quantities_path: Path,
        embedding_model: str,
        use_semantic: bool,
        thresholds: QueryThresholds | None = None,
        qwen_on_unhandled_requirements: bool = True,
    ) -> None:
        self.thresholds = thresholds or QueryThresholds()
        self.qwen_on_unhandled_requirements = qwen_on_unhandled_requirements
        relations = _load_jsonl(relations_path)
        quantities = _load_jsonl(quantities_path)

        self.relations_path = relations_path
        self.quantities_path = quantities_path
        self.relations = {_canonical(x["label"]): x for x in relations}
        self.labels = list(self.relations)
        self.label_to_index = {label: i for i, label in enumerate(self.labels)}
        self.label_aliases: list[tuple[str, ...]] = []
        for label in self.labels:
            words = label.split()
            last = words[-1]
            plural = _IRREGULAR_PLURAL.get(last)
            if plural is None:
                plural = (
                    last[:-1] + "ies"
                    if last.endswith("y")
                    else (last + "es" if last.endswith(("s", "x", "z", "ch", "sh")) else last + "s")
                )
            self.label_aliases.append((label, " ".join(words[:-1] + [plural])))
        self.aliases_by_label = dict(zip(self.labels, self.label_aliases))
        self.natural_aliases = {
            source: target
            for source, target in _NATURAL_OBJECT_ALIASES.items()
            if target in self.relations
        }
        self.surface_aliases_by_label: dict[str, set[str]] = {
            label: set(aliases) for label, aliases in self.aliases_by_label.items()
        }
        for surface, target in self.natural_aliases.items():
            self.surface_aliases_by_label[target].add(surface)
        self.quantity_by_phrase = {_norm(x["phrase"]): x for x in quantities}
        self.quantity_phrases = list(self.quantity_by_phrase)
        self.quantity_aliases = {
            source: target
            for source, target in _NATURAL_QUANTITY_ALIASES.items()
            if target in self.quantity_by_phrase
        }

        # Longest phrase first prevents "few" from stealing "quite a few".
        phrases = sorted(self.quantity_by_phrase, key=lambda s: (-len(s.split()), -len(s)))
        phrase_alt = "|".join(re.escape(p).replace(r"\ ", r"\s+") for p in phrases)
        number_words = sorted(set(_NUMBER_SMALL) | {"hundred", "thousand"}, key=len, reverse=True)
        number_atom = "|".join(number_words)
        number_sequence = rf"(?:{number_atom})(?:[\s-]+(?:and[\s-]+)?(?:{number_atom}))*"
        self.quantity_re = re.compile(
            rf"(?<!\w)(?P<qty>\d+(?:\.\d+)?|{phrase_alt}|{number_sequence})(?!\w)",
            re.IGNORECASE,
        )
        # Comparators must be consumed together with their number.  Letting the
        # generic quantity regex see only "no" in "no more than four" creates
        # two contradictory constraints (zero and exactly four).
        comparison_ops = (
            r"no\s+more\s+than|at\s+most|no\s+fewer\s+than|at\s+least|"
            r"fewer\s+than|less\s+than|more\s+than|greater\s+than|"
            r"around|about|approximately|roughly|exactly|over|under"
        )
        self.comparison_quantity_re = re.compile(
            rf"(?<!\w)(?P<op>{comparison_ops})\s+"
            rf"(?P<qty>\d+(?:\.\d+)?|{number_sequence})(?!\w)",
            re.IGNORECASE,
        )

        self.semantic_model = None
        self.label_embeddings = None
        self.quantity_embeddings = None
        self.concept_keys = list(_CONCEPT_MEMBERS)
        self.concept_embeddings = None
        self.scene_factor_keys = list(_SCENE_FACTOR_RULES)
        self.scene_factor_embeddings = None
        self.semantic_error = None
        self.backend = "lexical"
        self._scene_generator = None
        self._scene_embedder = None
        if use_semantic:
            try:
                from sentence_transformers import SentenceTransformer

                self.semantic_model = SentenceTransformer(
                    embedding_model, cache_folder=huggingface_cache()
                )
                self.label_embeddings = self._encode_semantic(
                    self.labels,
                    batch_size=256,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                ).astype(np.float32)
                self.quantity_embeddings = self._encode_semantic(
                    self.quantity_phrases,
                    batch_size=256,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                ).astype(np.float32)
                concept_prompts = []
                for key in self.concept_keys:
                    aliases, members = _CONCEPT_MEMBERS[key]
                    concept_prompts.append(
                        f"{key.replace('_', ' ')} such as " + ", ".join(sorted(aliases | members))
                    )
                self.concept_embeddings = self._encode_semantic(
                    concept_prompts,
                    batch_size=64,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                ).astype(np.float32)
                scene_factor_prompts = [
                    f"{key.replace('_', ' ')}: "
                    + ", ".join(sorted(_SCENE_FACTOR_RULES[key]["aliases"]))
                    for key in self.scene_factor_keys
                ]
                self.scene_factor_embeddings = self._encode_semantic(
                    scene_factor_prompts,
                    batch_size=32,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                ).astype(np.float32)
                self.backend = f"hybrid:{embedding_model}"
            except Exception as exc:
                # Still runnable; typo/plural/token-containment matching remains available.
                self.backend = "lexical (install sentence-transformers for semantic mapping)"
                self.semantic_error = f"{type(exc).__name__}: {exc}"
                self.semantic_model = None

        try:
            from rapidfuzz.fuzz import WRatio, ratio

            self._fuzzy = lambda a, b: WRatio(a, b) / 100.0
            self._strict_fuzzy = lambda a, b: ratio(a, b) / 100.0
            self.backend += "+rapidfuzz"
        except ImportError:
            self._fuzzy = lambda a, b: SequenceMatcher(None, a, b).ratio()
            self._strict_fuzzy = self._fuzzy

    def _encode_semantic(self, *args, **kwargs):
        try:
            return self.semantic_model.encode(*args, **kwargs)
        except Exception as exc:
            raise _SemanticMappingUnavailable(str(exc)) from exc

    def _resolve_natural_alias(self, canonical_phrase: str) -> tuple[str, str] | None:
        """Resolve exact or suffix aliases, preferring the longest phrase."""
        words = canonical_phrase.split()
        for width in range(min(4, len(words)), 0, -1):
            suffix = " ".join(words[-width:])
            target = self.natural_aliases.get(suffix)
            if target is not None:
                return target, suffix
        return None

    def _resolve_head_label(self, canonical_phrase: str) -> tuple[str, str, str, float] | None:
        """Resolve the rightmost noun/head phrase before considering modifiers.

        English attributive modifiers normally precede the noun, so suffixes are
        checked longest-first: ``large red traffic light`` resolves through
        ``traffic light``; ``red car`` through ``car``.
        """
        words = canonical_phrase.split()
        for width in range(min(4, len(words)), 0, -1):
            suffix = " ".join(words[-width:])
            target = self.natural_aliases.get(suffix)
            if target is not None:
                return target, suffix, "natural_alias", 0.99
            if suffix in self.relations:
                method = "exact" if width == len(words) else "head_noun"
                return suffix, suffix, method, 1.0
        return None

    def _quantity_record(self, surface: str) -> dict[str, Any] | None:
        clean = _norm(surface)
        if re.fullmatch(r"\d+(?:\.\d+)?", clean):
            value = float(clean)
            return {
                "min_count": value,
                "max_count": value,
                "representative_count": value,
                "confidence": "high",
                "range_type": "exact",
            }
        word_value = _parse_number_words(clean)
        # Prefer explicit records such as zero/one/two; otherwise synthesize exact range.
        if clean in self.quantity_by_phrase:
            return self.quantity_by_phrase[clean]
        if word_value is not None:
            return {
                "min_count": word_value,
                "max_count": word_value,
                "representative_count": word_value,
                "confidence": "high",
                "range_type": "exact",
            }
        return None

    @staticmethod
    def _apply_comparator(operator: str, record: dict[str, Any]) -> dict[str, Any]:
        """Turn a comparative natural-language quantity into an interval."""
        op = _norm(operator)
        value = float(record["representative_count"])
        integer_value = value.is_integer()
        if op in {"at least", "no fewer than"}:
            low, high, range_type = value, None, "lower_bounded"
        elif op in {"more than", "greater than", "over"}:
            low = value + (1.0 if integer_value else 1e-9)
            high, range_type = None, "lower_bounded"
        elif op in {"at most", "no more than"}:
            low, high, range_type = 0.0, value, "upper_bounded"
        elif op in {"fewer than", "less than", "under"}:
            low = 0.0
            high = value - (1.0 if integer_value else 1e-9)
            high = max(0.0, high)
            range_type = "upper_bounded"
        elif op in {"around", "about", "approximately", "roughly"}:
            tolerance = max(1.0, 0.20 * value)
            low, high = max(0.0, value - tolerance), value + tolerance
            range_type = "approximate"
        else:
            low = high = value
            range_type = "exact"
        return {
            "min_count": low,
            "max_count": high,
            "representative_count": value,
            "confidence": "high",
            "range_type": range_type,
        }

    def _map_quantity_modifier(self, text: str, threshold: float) -> dict[str, Any]:
        p = _norm(text)
        if p in self.quantity_by_phrase:
            return {"phrase": p, "score": 1.0, "accepted": True, "method": "exact"}

        words = p.split()
        for width in range(min(4, len(words)), 0, -1):
            suffix = " ".join(words[-width:])
            target = self.quantity_aliases.get(suffix)
            if target is not None:
                return {
                    "phrase": target,
                    "score": 0.99,
                    "accepted": True,
                    "method": "natural_alias",
                }

        lexical = np.array(
            [
                max(
                    self._strict_fuzzy(" ".join(words[-w:]), candidate)
                    for w in range(1, min(4, len(words)) + 1)
                )
                for candidate in self.quantity_phrases
            ],
            dtype=np.float32,
        )
        best = int(np.argmax(lexical))
        scores = lexical
        method = "lexical"
        if self.semantic_model is not None and self.quantity_embeddings is not None:
            vector = self._encode_semantic(
                [text],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )[0].astype(np.float32)
            semantic = self.quantity_embeddings @ vector
            scores = np.maximum(lexical, 0.65 * semantic + 0.35 * lexical)
            best = int(np.argmax(scores))
            method = "hybrid"
        score = float(scores[best])
        return {
            "phrase": self.quantity_phrases[best],
            "score": round(score, 6),
            "accepted": score >= threshold,
            "method": method,
        }

    def _fallback_modifier_constraint(
        self, query: str, object_threshold: float, quantity_threshold: float
    ) -> QuantityConstraint | None:
        tokens = re.findall(r"[A-Za-z][A-Za-z'-]*", query)
        if len(tokens) < 2:
            return None

        candidates: list[tuple[float, str, dict[str, Any], dict[str, Any]]] = []

        def consider(modifier: str, object_phrase: str) -> None:
            qmap = self._map_quantity_modifier(modifier, quantity_threshold)
            if not qmap["accepted"]:
                return
            omap = self.map_labels([object_phrase], object_threshold)[0]
            if omap["accepted"]:
                candidates.append((qmap["score"] + omap["score"], object_phrase, qmap, omap))

        # Pre-nominal modifiers in a query with a typo: "very crowdded public park".
        for boundary in range(1, len(tokens)):
            obj = " ".join(tokens[boundary:])
            prefix = tokens[:boundary]
            for width in range(1, min(4, len(prefix)) + 1):
                consider(" ".join(prefix[-width:]), obj)

        # Predicate adjective: "the park is overcrowded".
        for i, token in enumerate(tokens):
            if (
                token.casefold() in {"is", "are", "was", "were", "looks", "seems"}
                and 0 < i < len(tokens) - 1
            ):
                consider(" ".join(tokens[i + 1 : i + 5]), " ".join(tokens[max(0, i - 4) : i]))

        if not candidates:
            return None
        _, object_phrase, qmap, _ = max(candidates, key=lambda x: x[0])
        record = self.quantity_by_phrase[qmap["phrase"]]
        return QuantityConstraint(
            surface_quantity=qmap["phrase"],
            object_phrase=object_phrase,
            minimum=float(record["min_count"]),
            maximum=None if record.get("max_count") is None else float(record["max_count"]),
            representative=float(record["representative_count"]),
            confidence=str(record.get("confidence", "medium")),
            range_type=str(record.get("range_type", "fuzzy")),
            quantity_mapping_method=qmap["method"],
            mapped_quantity_phrase=qmap["phrase"],
            quantity_mapping_score=float(qmap["score"]),
        )

    @staticmethod
    def _object_after(query: str, end: int) -> str:
        tail = query[end:]
        tail = re.sub(r"^\s+(?:of\s+)?", "", tail, flags=re.IGNORECASE)
        # Stop at punctuation or a new clause/conjunction.
        raw_tokens = re.findall(r"[A-Za-z][A-Za-z'-]*|[,;.!?]", tail)
        kept: list[str] = []
        for token in raw_tokens:
            normalized = _norm(token)
            if token in ",;.!?" or normalized in _STOP_AFTER_OBJECT:
                break
            kept.append(token)
            if len(kept) == 6:
                break
        # Leading determiners do not describe the object.
        while kept and _norm(kept[0]) in {"a", "an", "the", "of"}:
            kept.pop(0)
        return " ".join(kept)

    def _is_nonquantity_numeric_use(self, query: str, match: re.Match[str]) -> bool:
        """Reject numerals used as ordinals, list markers, or post-nominal IDs."""
        surface = match.group("qty")
        if not re.fullmatch(r"\d+(?:\.\d+)?", surface):
            return False

        before = query[: match.start()]
        after = query[match.end() :]

        # 1st/2nd/23rd/4th (normally excluded by the regex look-ahead too).
        if re.match(r"(?:st|nd|rd|th)\b", after, flags=re.IGNORECASE):
            return True
        # Enumerations/references: "1. car", "2) bus", "[3] person", "#4".
        if re.match(r"\s*[.)\]:](?:\s|$)", after) or before.rstrip().endswith(("#", "[")):
            return True

        # A known object immediately before the number strongly indicates an ID:
        # "car 1", "red bus 2". Check suffixes up to four tokens.
        prefix_words = re.findall(r"[A-Za-z][A-Za-z'-]*", before)[-4:]
        for width in range(1, len(prefix_words) + 1):
            if _canonical(" ".join(prefix_words[-width:])) in self.relations:
                return True
        return False

    def _first_non_article_quantity_match(self, text: str) -> re.Match[str] | None:
        """Find a real quantity while leaving ``a/an`` to article fallback.

        Treating the determiner in "a pet-friendly path with several animals"
        as the first quantity hides the meaningful "several animals" relation.
        """
        for match in self.quantity_re.finditer(text):
            if _norm(match.group("qty")) in {"a", "an"}:
                continue
            if self._is_nonquantity_numeric_use(text, match):
                continue
            return match
        return None

    @staticmethod
    def _quantity_is_negated(query: str, match: re.Match[str]) -> bool:
        """Negation immediately governing this quantity, not a remote clause."""
        prefix = query[: match.start()]
        return bool(
            re.search(
                r"(?:\bnot|\bisn['’]?t|\baren['’]?t|\bwasn['’]?t|\bweren['’]?t)\s+"
                r"(?:(?:a|an|the|very|too|quite|so)\s+)*$",
                prefix,
                re.IGNORECASE,
            )
        )

    @staticmethod
    def _negated_scene_rule(phrase: str) -> str | None:
        """Only negate scene adjectives with a defined positive detector rule."""
        match = re.search(
            r"\b(?:not|isn['’]?t|aren['’]?t|wasn['’]?t|weren['’]?t)\s+"
            r"(?:(?:so|very|too|a|an)\s+)?"
            r"(?P<word>crowded|overcrowded|packed|congested|busy|quiet)\b",
            phrase,
            re.IGNORECASE,
        )
        if match is None:
            return None
        word = _norm(match.group("word"))
        if word in {"crowded", "overcrowded", "packed"}:
            return "crowded_scene"
        if word in {"congested", "busy"}:
            return (
                "heavy_traffic"
                if re.search(
                    r"\b(?:road|street|traffic|highway|intersection)\b",
                    phrase,
                    re.IGNORECASE,
                )
                else "crowded_scene"
            )
        return "quiet_scene"

    def extract_constraints(
        self,
        query: str,
        object_threshold: float | None = None,
        quantity_threshold: float | None = None,
        _split_clauses: bool = True,
    ) -> list[QuantityConstraint]:
        object_threshold = (
            self.thresholds.object_match if object_threshold is None else object_threshold
        )
        quantity_threshold = (
            self.thresholds.quantity_modifier_match
            if quantity_threshold is None
            else quantity_threshold
        )
        if _split_clauses:
            query = strip_request_wrapper(query)
            clauses = [
                part.strip()
                for part in re.split(r"\s*(?:[,;]|\band\b)\s*", query, flags=re.IGNORECASE)
                if part.strip()
            ]
            if len(clauses) > 1:
                combined: list[QuantityConstraint] = []
                for clause in clauses:
                    combined.extend(
                        self.extract_constraints(
                            clause,
                            object_threshold,
                            quantity_threshold,
                            _split_clauses=False,
                        )
                    )
                return combined

        constraints: list[QuantityConstraint] = []
        # A simple clause normally expresses one quantity-object relation.  Parse
        # a comparator first and consume it atomically; otherwise use the first
        # valid fuzzy/exact quantity.  This also prevents the "two" inside
        # "a few two-wheelers" from becoming a second constraint.
        comparison_match = next(self.comparison_quantity_re.finditer(query), None)
        matches: list[tuple[re.Match[str], str | None]] = []
        if comparison_match is not None:
            matches.append((comparison_match, comparison_match.group("op")))
        else:
            match = self._first_non_article_quantity_match(query)
            if match is not None:
                matches.append((match, None))

        for match, operator in matches:
            record = self._quantity_record(match.group("qty"))
            if record is not None and operator is not None:
                record = self._apply_comparator(operator, record)
            obj = self._object_after(query, match.end())
            if record is None or not obj:
                continue
            surface = match.group(0) if operator is not None else match.group("qty")
            negated = self._quantity_is_negated(query, match)
            constraints.append(
                QuantityConstraint(
                    surface_quantity=("not " + surface) if negated else surface,
                    object_phrase=obj,
                    minimum=float(record["min_count"]),
                    maximum=None if record.get("max_count") is None else float(record["max_count"]),
                    representative=float(record["representative_count"]),
                    confidence=str(record.get("confidence", "medium")),
                    range_type=str(record.get("range_type", "fuzzy")),
                    quantity_mapping_method="comparative" if operator is not None else "exact",
                    mapped_quantity_phrase=(
                        f"{_norm(operator)} {_norm(match.group('qty'))}"
                        if operator is not None
                        else _norm(match.group("qty"))
                    ),
                    quantity_mapping_score=1.0,
                    negated_quantity=negated,
                )
            )
        # Without an explicit quantity, a leading "a" or "an" can imply one object.
        # Scene phrases are handled separately.
        article_was_scene_phrase = False
        if not constraints:
            article_match = re.match(r"^\s*(?:a|an)\s+(.+?)\s*$", query, re.IGNORECASE)
            if article_match:
                object_phrase = article_match.group(1)
                scene_rule, scene_method, _ = self._classify_scene_factor(object_phrase)
                head_match = self._resolve_head_label(_canonical(object_phrase))
                head_label = head_match[0] if head_match is not None else None
                is_scene_phrase = (
                    scene_rule is not None and scene_method in {"scene_rule", "fuzzy_scene_rule"}
                ) or head_label in _SCENE_CONTAINER_NOUNS
                article_was_scene_phrase = is_scene_phrase
                if not is_scene_phrase:
                    constraints.append(
                        QuantityConstraint(
                            surface_quantity=article_match.group(0).split()[0],
                            object_phrase=object_phrase,
                            minimum=1.0,
                            maximum=1.0,
                            representative=1.0,
                            confidence="high",
                            range_type="exact",
                            quantity_mapping_method="implicit_article",
                            mapped_quantity_phrase="one",
                            quantity_mapping_score=1.0,
                        )
                    )
        if (
            not constraints
            and not article_was_scene_phrase
            and self._negated_scene_rule(query) is None
        ):
            fallback = self._fallback_modifier_constraint(
                query, object_threshold, quantity_threshold
            )
            if fallback is not None:
                constraints.append(fallback)
        return constraints

    def map_labels(self, phrases: Iterable[str], threshold: float) -> list[dict[str, Any]]:
        phrases = list(phrases)
        canonical_phrases = [_canonical(p) for p in phrases]
        direct_matches = [self._resolve_head_label(p) for p in canonical_phrases]
        nonexact_positions = [
            i for i, p in enumerate(canonical_phrases) if direct_matches[i] is None
        ]
        semantic_by_position: dict[int, np.ndarray] = {}
        if self.semantic_model is not None and nonexact_positions:
            vectors = self._encode_semantic(
                [phrases[i] for i in nonexact_positions],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype(np.float32)
            semantic_by_position = dict(zip(nonexact_positions, vectors))

        results = []
        for row_index, phrase in enumerate(phrases):
            p = canonical_phrases[row_index]
            direct_match = direct_matches[row_index]
            if direct_match is not None:
                target, matched_surface, method, score = direct_match
                results.append(
                    {
                        "label": target,
                        "score": score,
                        "accepted": True,
                        "method": method,
                        "matched_alias": matched_surface if method == "natural_alias" else None,
                        "matched_head": matched_surface,
                    }
                )
                continue

            # No known exact head: compare only right-edge candidates using strict
            # edit similarity. This prevents an adjective such as "red" from
            # winning merely because it is itself a YOLO label in "red peoplee".
            words = p.split()
            suffixes = [" ".join(words[-width:]) for width in range(1, min(3, len(words)) + 1)]
            lexical = np.empty(len(self.labels), dtype=np.float32)
            for i, label in enumerate(self.labels):
                lexical[i] = max(
                    self._strict_fuzzy(suffix, alias)
                    for suffix in suffixes
                    for alias in self.label_aliases[i]
                )

            if row_index not in semantic_by_position:
                best = int(np.argmax(lexical))
                score = float(lexical[best])
                method = "lexical"
            else:
                semantic = self.label_embeddings @ semantic_by_position[row_index]
                # Union of strong spelling and meaning matches. This lets "red cras"
                # recover through spelling while "automobile" recovers semantically.
                hybrid = np.maximum(lexical, 0.60 * semantic + 0.40 * lexical)
                best = int(np.argmax(hybrid))
                score = float(hybrid[best])
                method = "hybrid"

            results.append(
                {
                    "label": self.labels[best],
                    "score": round(score, 6),
                    "accepted": score >= threshold,
                    "method": method,
                    "matched_head": suffixes[0],
                }
            )
        return results

    def _infer_scene_labels(
        self,
        query,
        label_counts,
        *,
        generator=None,
        embedding_model=None,
        k=8,
        seed=42,
        temperature=0.12,
        deterministic=False,
        cache_path="yoloe26_label_embeddings.npz",
        checkpoint=None,
        selection_cache=None,
        any_states=None,
    ):
        """Best-available query mapping; observations never influence label choice."""
        quantities = {}
        if selection_cache is not None:
            features = [Feature(**row) for row in selection_cache["features"]]
            for feature in features:
                register_quantity_spec(feature.quantity_spec, quantities)
            selected = selection_cache["selected"]
            evidence_pool = selection_cache["evidence_pool"]
            interpretation = selection_cache["interpretation"]
            LOG.info("selector.query_cache.hit; Qwen and mapping skipped")
        else:
            labels = (
                load_yoloe_labels(checkpoint=checkpoint)
                if checkpoint is not None
                else sorted(
                    (row["label_id"], row["label"]) for row in _load_jsonl(self.relations_path)
                )
            )
            if not labels or len(labels) != len({i for i, _ in labels}):
                raise ValueError("Object labels must be nonempty with unique IDs")
            if generator is None:
                try:
                    if self._scene_generator is None:
                        if getattr(self, "_scene_generator_unavailable", False):
                            raise InterpretationUnavailable(
                                "Qwen unavailable; using query fallback"
                            )
                        self._scene_generator = QwenGenerator(SCENE_GENERATOR_MODEL)
                    generator = self._scene_generator
                except Exception as exc:
                    self._scene_generator_unavailable = True
                    LOG.warning("selector.generator.fallback error=%s", exc)

                    def generator(_):
                        return "{}"

            matrix = None
            embedding_attempted = False

            def map_features(features, working, raw, relaxed):
                nonlocal embedding_model, matrix, embedding_attempted
                normal = [
                    (i, f) for i, f in enumerate(features) if _weather_label(f.object_hint) is None
                ]
                needs_embedding = bool(
                    normal
                )  # Also expand exact Qwen labels against detector vocabulary.
                if needs_embedding and not embedding_attempted:
                    embedding_attempted = True
                    try:
                        if embedding_model is None:
                            if self._scene_embedder is None:
                                if getattr(self, "_scene_embedder_unavailable", False):
                                    raise RuntimeError(
                                        "Embedding model unavailable; using lexical mapping"
                                    )
                                from sentence_transformers import SentenceTransformer

                                self._scene_embedder = SentenceTransformer(
                                    SCENE_EMBEDDING_MODEL, cache_folder=huggingface_cache()
                                )
                            embedding_model = self._scene_embedder
                        key = (id(embedding_model), tuple(labels))
                        cached_matrix = getattr(self, "_image_label_matrix", None)
                        if cached_matrix is not None and cached_matrix[0] == key:
                            matrix = cached_matrix[1]
                        else:
                            matrix = get_label_embeddings(
                                embedding_model, SCENE_EMBEDDING_MODEL, labels, cache_path
                            )
                            self._image_label_matrix = (key, matrix)
                    except Exception as exc:
                        self._scene_embedder_unavailable = True
                        embedding_model, matrix = None, None
                        LOG.warning("selector.embeddings.fallback error=%s", exc)
                result = []
                if normal:
                    mapped = generate_candidates(
                        embedding_model, [f for _, f in normal], working, labels, matrix
                    )
                    for candidate in mapped:
                        result.append(
                            Candidate(
                                candidate.label_id,
                                candidate.label,
                                normal[candidate.feature_index][0],
                                candidate.quantity,
                                candidate.object_similarity,
                                candidate.phrase_similarity,
                                candidate.relevance,
                                candidate.output_phrase,
                                candidate.comparison_group,
                            )
                        )
                for i, feature in enumerate(features):
                    weather = _weather_label(feature.object_hint)
                    if weather is not None:
                        result.append(
                            Candidate(
                                -1 - list(_WEATHER_ALIASES).index(weather),
                                weather,
                                i,
                                working[feature.quantity],
                                1.0,
                                1.0,
                                1.0,
                                feature.description,
                                "weather",
                            )
                        )
                return result

            interpreted = interpret_query(query, quantities, generator, post_validate=map_features)
            features = list(interpreted)
            interpretation = interpreted.interpretation
            candidates = interpreted.validation_data
            selected = select_k(
                candidates,
                features,
                min(k, len({c.label_id for c in candidates})),
                seed=seed,
                temperature=max(temperature, 1e-6),
                deterministic=True,
            )
            evidence_pool = []
            for i, feature in enumerate(features):
                candidate = next((c for c in candidates if c.feature_index == i), None)
                if candidate is None:
                    evidence_pool.append([])
                elif candidate.comparison_group == "weather":
                    evidence_pool.append(
                        [
                            {
                                "label": candidate.label,
                                "object_cosine": 1.0,
                                "kind": "weather",
                                "method": "weather",
                            }
                        ]
                    )
                else:
                    evidence_pool.append(
                        self._image_evidence_pool(
                            candidate.label, quantities[feature.quantity], labels, matrix
                        )
                    )
        weather_states = {}
        for name, value in (any_states or {}).items():
            label = _weather_label(name)
            if label is not None and value in ANY_VALUES:
                spec = self._parse_any_object_label(name, value)
                weather_states[label] = not spec["negative"]
        mapped = []
        for i, feature in enumerate(features):
            group = evidence_pool[i]
            evidence = []
            known = True
            seen_labels = set()
            for item in group:
                identity = (item.get("kind", "object"), _canonical(item["label"]))
                if identity in seen_labels:
                    continue
                seen_labels.add(identity)
                weather = item.get("kind") == "weather"
                available = item["label"] in weather_states if weather else True
                observed = (
                    float(weather_states.get(item["label"], False))
                    if weather
                    else float(label_counts.get(_canonical(item["label"]), 0.0))
                )
                if not math.isfinite(observed) or observed < 0:
                    raise ValueError("Observed counts must be finite and nonnegative")
                known = known and available
                evidence.append(
                    {
                        "label": item["label"],
                        "cosine": item["object_cosine"],
                        "count": observed,
                        "eligible_for_evidence": available,
                        "evidence_source": "weather_state" if weather else "query_class_match",
                        "matching_method": item.get("method", "exact"),
                    }
                )
            observed = sum(item["count"] for item in evidence)
            quantity = quantities[feature.quantity]
            preference = (
                self._qwen_quantity_score(observed, quantity) if known and evidence else 0.0
            )
            if known and group and group[0].get("kind") == "weather":
                # Weather is Boolean evidence, never an estimated count/intensity.
                if quantity.mode in {"present", "more"}:
                    preference = float(observed > 0)
                elif quantity.mode == "less":
                    preference = (
                        float(observed > 0) if quantity.require_presence else float(observed == 0)
                    )
            mapped.append(
                {
                    "object_hint": feature.object_hint,
                    "family": feature.family,
                    "quantity": asdict(quantity),
                    "inferred_quantity_range": feature.inferred_quantity_range,
                    "quantity_spec": feature.quantity_spec,
                    "source_parts": feature.source_parts,
                    "explicit": feature.explicit,
                    "candidates": evidence,
                    "observed": observed,
                    "preference_score": preference,
                    "effective_weight": 1.0,
                    "description": feature.description,
                }
            )
        score = sum(f["preference_score"] for f in mapped) / max(len(mapped), 1)
        LOG.info(
            "selector.evidence features=%s score=%s",
            [(f["object_hint"], f["observed"], f["preference_score"]) for f in mapped],
            score,
        )
        return {
            "interpretation": interpretation,
            "features": mapped,
            "selected": selected,
            "inferred_features": [asdict(f) for f in features],
            "selection_cache": {
                "interpretation": interpretation,
                "features": [asdict(f) for f in features],
                "selected": selected,
                "evidence_pool": evidence_pool,
            },
            "scene_similarity": score,
            "embedding_model": SCENE_EMBEDDING_MODEL,
        }

    def _image_evidence_pool(self, query_label, quantity, labels, matrix):
        """Compile Q-only matches once; never choose labels based on image counts."""
        noun = _canonical(query_label)
        names = [_canonical(name) for _, name in labels]
        aliases = set(self.surface_aliases_by_label.get(noun, ())) | {noun}
        # A zero upper bound is also a negative constraint.
        negative = quantity.mode == "absent" or (
            quantity.mode == "range" and quantity.max_count == 0
        )
        threshold = self.thresholds.qwen_image_match
        if negative:
            threshold = max(threshold, self.thresholds.qwen_image_match_negative)
        scores = None
        if matrix is not None and noun in names:
            scores = matrix @ matrix[names.index(noun)]
        matches = {}
        for j, (_, label) in enumerate(labels):
            detected = names[j]
            method, score = None, 1.0
            if detected == noun:
                method = "exact"
            elif detected in aliases or noun in self.surface_aliases_by_label.get(detected, ()):
                method = "alias"
            elif (
                scores is not None
                and math.isfinite(float(scores[j]))
                and float(scores[j]) >= threshold
            ):
                method, score = "embedding", float(max(-1.0, min(1.0, scores[j])))
            if method is not None and detected not in matches:
                matches[detected] = {
                    "label": label,
                    "object_cosine": score,
                    "kind": "object",
                    "method": method,
                }
        pool = sorted(
            matches.values(),
            key=lambda x: (
                {"exact": 0, "alias": 1, "embedding": 2}[x["method"]],
                -x["object_cosine"],
                x["label"],
            ),
        )
        LOG.info(
            "selector.image_matches query=%s threshold=%s matches=%s",
            query_label,
            threshold,
            [(x["label"], x["method"], round(x["object_cosine"], 4)) for x in pool],
        )
        return pool

    def _qwen_quantity_score(self, observed: float, quantity) -> float:
        """Evaluate the selected operation; directional preferences have no hard cutoff."""
        if not math.isfinite(observed) or observed < 0:
            raise ValueError("Observed quantity must be finite and nonnegative")
        mode = quantity.mode
        scale = self.thresholds.qwen_count_scale
        if mode == "more":
            return observed / (observed + scale)
        if mode == "less":
            if quantity.require_presence and observed == 0:
                return 0.0
            return scale / (observed + scale)
        if mode == "present":
            return float(observed > 0)
        if mode == "absent":
            return float(observed == 0)
        if mode != "range" or quantity.min_count is None:
            raise ValueError(f"Invalid Qwen scoring mode: {mode!r}")
        if observed == 0 and quantity.min_count > 0:
            return 0.0
        return self._range_similarity(
            observed,
            float(quantity.min_count),
            None if quantity.max_count is None else float(quantity.max_count),
            1.0,
        )

    @staticmethod
    def _scene_label_matches_hint(hint: str, label: str) -> bool:
        """Keep semantically related but different YOLO labels out of count evidence."""
        noun, detector_label = _canonical(hint), _canonical(label)
        if noun in {"person", "people", "individual", "human"}:
            return detector_label in _CONCEPT_MEMBERS["people"][1] | {"swimmer"}
        if noun in {"tree", "trees"}:
            return detector_label == "tree" or detector_label.endswith(" tree")
        if noun in {"bird", "birds"}:
            return (
                detector_label == "bird"
                or detector_label.endswith(" bird")
                or detector_label == "duck"
            )
        if noun in {"car", "cars"}:
            return detector_label in {
                "car",
                "sedan",
                "taxi",
                "automobile",
                "hatchback",
                "suv",
            }
        if noun == "sky":
            return detector_label == "sky"
        if noun in {"path", "trail", "walking path"}:
            return detector_label in {
                "path",
                "trail",
                "walking path",
                "footpath",
                "sidewalk",
            }
        return True

    @staticmethod
    def _scene_detected_label_matches_hint(hint: str, label: str) -> bool:
        """Match a detected class to a generated noun without broad scene guesses."""
        noun, detected = _canonical(hint), _canonical(label)
        if not noun or not detected:
            return False
        if noun == detected:
            return True
        # Allow descriptive prefixes on either side, e.g. "tropical fish"
        # and "fish", while requiring a whole noun at the right edge.
        if noun.endswith(" " + detected) or detected.endswith(" " + noun):
            return True
        # Some species are compound single-word names ("goldfish"). Restrict
        # this spelling rule to fish to avoid cat -> catfish and car -> carpet.
        if noun == "fish" and detected.endswith("fish"):
            return True
        if detected == "fish" and noun.endswith("fish"):
            return True
        return False

    def _expand_to_detected_labels(
        self,
        query_label: str,
        query_phrase: str,
        label_counts: dict[str, float],
        threshold: float,
        max_objects: int | None,
        quantity_range_type: str,
        exact_zero: bool = False,
    ) -> list[dict[str, Any]]:
        """Resolve a natural-language object concept against labels present in D.

        A comparison group is a unit-conversion aid, not an is-a relation.  In
        particular, car/bus/bicycle sharing ``road_vehicle_pce`` must never make
        "no bicycle" observe every car.  Known compositional concepts use a
        curated guardrail; unknown concepts use whole-phrase AI similarity.
        """
        q = _canonical(query_phrase)
        q_head = q.split()[-1] if q.split() else q

        # Density of a place is supported by people, not every countable object
        # in the scene (trees, benches and the sun do not make a place crowded).
        is_scene_container = (
            query_label in _SCENE_CONTAINER_NOUNS or q_head in _SCENE_CONTAINER_NOUNS
        )
        if not is_scene_container and self.semantic_model is not None:
            probe = self._encode_semantic(
                [query_label, "a physical place area scene location or environment"],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype(np.float32)
            is_scene_container = float(probe[0] @ probe[1]) >= self.thresholds.scene_container_match
        if is_scene_container and quantity_range_type in _DENSITY_RANGE_TYPES:
            member_set = _CONCEPT_MEMBERS["people"][1]
            expanded = [
                {
                    "label": label,
                    "count": count,
                    "method": "density_people_expansion",
                    "mapping_score": 1.0,
                    "contribution_in_query_units": count,
                }
                for label, count in label_counts.items()
                if label in member_set and count > 0
            ]
            expanded.sort(key=lambda x: (-x["count"], x["label"]))
            return expanded if max_objects is None else expanded[:max_objects]

        # Longest matching concept alias wins.  Requiring phrase containment at
        # word boundaries prevents "car" from matching "watercraft".
        padded_q = f" {q} "
        concept_candidates: list[tuple[int, str, set[str]]] = []
        for concept, (aliases, members) in _CONCEPT_MEMBERS.items():
            for alias in aliases:
                if q == alias or f" {alias} " in padded_q:
                    concept_candidates.append((len(alias.split()), concept, members))
        if concept_candidates:
            _, concept, members = max(concept_candidates, key=lambda x: x[0])
            expanded = [
                {
                    "label": label,
                    "count": count,
                    "method": f"concept:{concept}",
                    "mapping_score": 1.0,
                    "contribution_in_query_units": count,
                }
                for label, count in label_counts.items()
                if label in members and count > 0
            ]
            expanded.sort(key=lambda x: (-x["count"], x["label"]))
            return expanded if max_objects is None else expanded[:max_objects]

        # For an unseen collective noun, let the embedding model select a known
        # concept from the *whole phrase*. Do not broaden an already-recognized
        # concrete head such as "bus" into the generic vehicle category.
        if (
            self.semantic_model is not None
            and self.concept_embeddings is not None
            and self._resolve_head_label(q) is None
        ):
            concept_vector = self._encode_semantic(
                [query_phrase],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )[0].astype(np.float32)
            concept_scores = self.concept_embeddings @ concept_vector
            best_concept_index = int(np.argmax(concept_scores))
            concept_score = float(concept_scores[best_concept_index])
            concept_threshold = (
                self.thresholds.zero_concept_match if exact_zero else self.thresholds.concept_match
            )
            if concept_score >= concept_threshold:
                concept = self.concept_keys[best_concept_index]
                members = _CONCEPT_MEMBERS[concept][1]
                expanded = [
                    {
                        "label": label,
                        "count": count,
                        "method": f"semantic_concept:{concept}",
                        "mapping_score": round(concept_score, 6),
                        "contribution_in_query_units": count,
                    }
                    for label, count in label_counts.items()
                    if label in members and count > 0
                ]
                if expanded:
                    expanded.sort(key=lambda x: (-x["count"], x["label"]))
                    return expanded if max_objects is None else expanded[:max_objects]

        semantic_scores: dict[str, float] = {}
        if self.semantic_model is not None and label_counts:
            vector = self._encode_semantic(
                [query_phrase],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )[0].astype(np.float32)
            for label in label_counts:
                semantic_scores[label] = float(
                    self.label_embeddings[self.label_to_index[label]] @ vector
                )

        expanded = []
        for label, count in label_counts.items():
            if label == query_label:
                method, score = "exact", 1.0
                contribution = count
            else:
                lexical = max(
                    self._strict_fuzzy(q_head, alias)
                    for alias in self.label_aliases[self.label_to_index[label]]
                )
                if semantic_scores:
                    semantic = semantic_scores[label]
                    score = max(lexical, 0.65 * semantic + 0.35 * lexical)
                    method = "hybrid_expansion"
                else:
                    score, method = lexical, "lexical_expansion"
                # Negative statements require stricter evidence; a merely related
                # object must not violate an exact absence constraint.
                effective_threshold = (
                    max(threshold, self.thresholds.zero_object_expansion)
                    if exact_zero
                    else threshold
                )
                if score < effective_threshold:
                    continue
                contribution = count
            expanded.append(
                {
                    "label": label,
                    "count": count,
                    "method": method,
                    "mapping_score": round(float(score), 6),
                    "contribution_in_query_units": contribution,
                }
            )

        expanded.sort(key=lambda x: (-x["mapping_score"], -x["count"], x["label"]))
        if max_objects is not None:
            expanded = expanded[:max_objects]
        return expanded

    @staticmethod
    def _range_similarity(
        observed: float,
        low: float,
        high: float | None,
        log_tolerance: float,
    ) -> float:
        if high is not None and low <= observed <= high:
            return 1.0
        if high is None and observed >= low:
            return 1.0
        if low == 0 and high == 0:
            return math.exp(-observed)  # "no X" should fall sharply once X appears.
        boundary = low if observed < low else float(high)
        # Compare counts on a log1p scale to allow zeros and reduce the impact of large absolute differences.
        distance = abs(math.log1p(observed) - math.log1p(boundary))
        # Gaussian/RBF decay is flat near the correct quantity (small errors lose
        # little score) but becomes steep for large multiplicative errors.
        return math.exp(-((distance / log_tolerance) ** 2))

    def _quantity_constraint_score(
        self,
        constraint: QuantityConstraint,
        observed: float,
        tolerance: float,
    ) -> tuple[float, list[float | None]]:
        low, high = constraint.minimum, constraint.maximum
        if not constraint.negated_quantity:
            return self._range_similarity(observed, low, high, tolerance), [low, high]
        if low == 0 and high == 0:
            return (1.0 if observed > 0 else 0.0), [1.0, None]
        if high is None:
            upper = max(0.0, math.ceil(low) - 1.0)
            return (1.0 if observed <= upper else 0.0), [0.0, upper]
        if low == 0:
            lower = math.floor(high) + 1.0
            return (1.0 if observed >= lower else 0.0), [lower, None]
        surface = _norm(constraint.surface_quantity)
        if re.search(r"\b(?:many|a lot|very many|hundreds|dozens)\b", surface):
            upper = max(0.0, math.ceil(low) - 1.0)
            return (1.0 if observed <= upper else 0.0), [0.0, upper]
        if re.search(r"\b(?:few|almost none)\b", surface):
            lower = math.floor(high) + 1.0
            return (1.0 if observed >= lower else 0.0), [lower, None]
        # Exact numbers and bounded intervals have a two-sided complement.
        return (1.0 if observed < low or observed > high else 0.0), [low, high]

    def _leading_scene_factor(self, query: str) -> str | None:
        """Return the unquantified scene phrase before the first constraint."""
        first_clause = re.split(r"[,;]", query, maxsplit=1)[0]
        # Prefer a full comparator even if a density adjective such as "crowded"
        # occurs earlier; that adjective belongs to the leading scene factor.
        match = self.comparison_quantity_re.search(first_clause)
        if match is None:
            match = self._first_non_article_quantity_match(first_clause)
        prefix = first_clause[: match.start()] if match is not None else first_clause
        prefix = re.sub(r"^\s*(?:a|an|the)\s+", "", prefix, flags=re.IGNORECASE)
        prefix = re.sub(
            r"\s+(?:with(?:\s+only)?|containing|including|having|that has)\s*$",
            "",
            prefix,
            flags=re.IGNORECASE,
        ).strip(" ,;:-")
        return prefix if len(_norm(prefix).split()) >= 2 else None

    def _classify_scene_factor(self, phrase: str) -> tuple[str | None, str, float]:
        canonical = _canonical(phrase)
        padded = f" {canonical} "
        candidates: list[tuple[float, int, str, str]] = []
        for key, rule in _SCENE_FACTOR_RULES.items():
            for alias in rule["aliases"]:
                if canonical == alias or f" {alias} " in padded:
                    candidates.append((1.0, len(alias.split()), key, "scene_rule"))
                else:
                    candidates.append(
                        (
                            self._strict_fuzzy(canonical, alias),
                            len(alias.split()),
                            key,
                            "fuzzy_scene_rule",
                        )
                    )
        best = max(candidates, default=(0.0, 0, "", "scene_rule"))
        if best[0] >= self.thresholds.scene_rule_lexical_match:
            return best[2], best[3], float(best[0])

        if self.semantic_model is not None and self.scene_factor_embeddings is not None:
            vector = self._encode_semantic(
                [phrase],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )[0].astype(np.float32)
            scores = self.scene_factor_embeddings @ vector
            index = int(np.argmax(scores))
            score = float(scores[index])
            # A low-confidence semantic match can misread 'happy park' as
            # 'quiet scene' and produce an unrelated count score.
            if score >= self.thresholds.scene_rule_semantic_match:
                return self.scene_factor_keys[index], "semantic_scene_rule", score
        return None, "not_evaluable", 0.0

    def _scene_factor_element(
        self, query: str, label_counts: dict[str, float], log_tolerance: float
    ) -> dict[str, Any] | None:
        phrase = self._leading_scene_factor(query)
        if self._negated_scene_rule(query) is not None and (
            phrase is None or self._negated_scene_rule(phrase) is None
        ):
            phrase = query
        if phrase is None:
            return None
        negated_rule = self._negated_scene_rule(phrase)
        if negated_rule is not None:
            rule_key, method, mapping_score = (
                negated_rule,
                "explicit_negated_scene_rule",
                1.0,
            )
        else:
            rule_key, method, mapping_score = self._classify_scene_factor(phrase)
        if rule_key is None:
            return {
                "text": phrase,
                "element_type": "scene_factor",
                "mapped_concept": None,
                "mapping_method": method,
                "mapping_score": 0.0,
                "evaluable": False,
                "satisfaction_percent": None,
                "status": "not_evaluable_from_object_counts",
                "evidence_objects": [],
            }

        rule = _SCENE_FACTOR_RULES[rule_key]
        group_evidence: list[list[dict[str, Any]]] = []
        group_counts: list[float] = []
        for members in rule["groups"]:
            evidence = [
                {"label": label, "count": count}
                for label, count in label_counts.items()
                if label in members and count > 0
            ]
            group_evidence.append(evidence)
            group_counts.append(sum(x["count"] for x in evidence))

        mode = rule["mode"]
        if mode == "crowd_density":
            observed = group_counts[0] if group_counts else 0.0
            similarity = self._range_similarity(observed, 20.0, 80.0, log_tolerance)
        elif mode == "sparse_scene":
            # Avoid double-counting a label that appears in more than one group.
            unique = {
                item["label"]: item["count"] for evidence in group_evidence for item in evidence
            }
            observed = sum(unique.values())
            similarity = self._range_similarity(observed, 0.0, 10.0, log_tolerance)
        elif mode == "heavy_traffic":
            observed = group_counts[0] if group_counts else 0.0
            similarity = self._range_similarity(observed, 40.0, None, log_tolerance)
        elif mode == "sparse_and_presence":
            sparse_unique = {
                item["label"]: item["count"] for evidence in group_evidence[:2] for item in evidence
            }
            sparse_observed = sum(sparse_unique.values())
            sparse_score = self._range_similarity(sparse_observed, 0.0, 10.0, log_tolerance)
            presence_score = 1.0 if any(group_counts[2:]) else 0.0
            observed = {
                "sparse_object_count": sparse_observed,
                "context_object_count": sum(group_counts[2:]),
            }
            similarity = math.sqrt(sparse_score * presence_score)
        else:
            observed = sum(group_counts)
            similarity = sum(1.0 if count > 0 else 0.0 for count in group_counts) / max(
                len(group_counts), 1
            )

        if negated_rule is not None:
            similarity = 1.0 - similarity
        percent = round(100.0 * similarity, 2)
        return {
            "text": phrase,
            "element_type": "scene_factor",
            "mapped_concept": f"not_{rule_key}" if negated_rule is not None else rule_key,
            "negated": negated_rule is not None,
            "mapping_method": method,
            "mapping_score": round(mapping_score, 6),
            "evaluable": True,
            "observed_value": observed,
            "satisfaction_percent": percent,
            "status": "satisfied"
            if percent >= 100 * self.thresholds.satisfied_score
            else ("partially_satisfied" if percent > 0 else "unsatisfied"),
            "evidence_objects": [item for evidence in group_evidence for item in evidence],
        }

    @staticmethod
    def _park_context_score(label_counts: dict[str, float]) -> tuple[float, list[str]]:
        """A quiet scene needs positive outdoor/park evidence to match a park."""
        present = {name for name, count in label_counts.items() if count > 0}
        direct = present & {"park", "public park", "city park", "garden", "playground"}
        vegetation = present & {
            "tree",
            "palm tree",
            "grass",
            "lawn",
            "flower",
            "bush",
            "shrub",
        }
        vegetation |= {name for name in present if name.endswith(" tree")}
        park_features = present & {
            "bench",
            "park bench",
            "path",
            "trail",
            "walking path",
            "play structure",
            "playground equipment",
            "pond",
            "lake",
            "fountain",
        }
        evidence = sorted(direct | vegetation | park_features)
        if direct or (vegetation and park_features) or len(vegetation) >= 2:
            return 1.0, evidence
        if vegetation:
            return 0.4, evidence
        if park_features:
            return 0.3, evidence
        return 0.0, evidence

    def _build_query_elements(
        self,
        query: str,
        details: list[dict[str, Any]],
        label_counts: dict[str, float],
        log_tolerance: float,
    ) -> list[dict[str, Any]]:
        """Build an explainable per-element satisfaction report for Q."""
        elements: list[dict[str, Any]] = []
        scene_element = self._scene_factor_element(query, label_counts, log_tolerance)
        scene_is_any_object = False
        if scene_element is not None:
            for item in details:
                if not item.get("any_value_match"):
                    continue
                any_score, _ = self._any_phrase_similarity(
                    scene_element["text"], item["object_text"]
                )
                if any_score >= self.thresholds.any_match:
                    scene_is_any_object = True
                    break
        if scene_element is not None and not scene_is_any_object:
            elements.append(scene_element)

        for item in details:
            percent = round(100.0 * float(item["quantity_similarity"]), 2)
            evaluable = item["mapped_label"] is not None
            elements.append(
                {
                    "text": item.get(
                        "display_text",
                        f"{item['quantity_text']} {item['object_text']}".strip(),
                    ),
                    "element_type": item.get("element_type", "quantity_object_constraint"),
                    "object_phrase": item["object_text"],
                    "mapped_object": item["mapped_label"],
                    "object_mapping_method": item["object_mapping_method"],
                    "object_mapping_score": item["object_mapping_score"],
                    "expected_range": item["expected_range_in_group_units"],
                    "observed_value": item["observed_group_value"],
                    "evaluable": evaluable,
                    "satisfaction_percent": percent if evaluable else None,
                    "status": (
                        "not_evaluable_from_object_counts"
                        if not evaluable
                        else (
                            "satisfied"
                            if percent >= 100 * self.thresholds.satisfied_score
                            else ("partially_satisfied" if percent > 0 else "unsatisfied")
                        )
                    ),
                    "evidence_objects": [
                        {
                            "label": evidence["label"],
                            "count": evidence["count"],
                            "mapping_method": evidence["method"],
                            "mapping_score": evidence["mapping_score"],
                        }
                        for evidence in item["expanded_detected_objects"]
                    ],
                }
            )

        # A nested safety condition is an independent element even though the
        # quantified head is "workers".
        if re.search(r"\bsafety[\s-]+equipment\b", query, re.IGNORECASE):
            safety_labels = {"safety equipment", "hard hat", "helmet", "safety vest"}
            evidence = [
                {"label": label, "count": count}
                for label, count in label_counts.items()
                if label in safety_labels and count > 0
            ]
            observed = sum(x["count"] for x in evidence)
            elements.append(
                {
                    "text": "safety equipment",
                    "element_type": "nested_object_condition",
                    "mapped_concept": "safety_equipment",
                    "mapping_method": "semantic_guardrail",
                    "mapping_score": 1.0,
                    "observed_value": observed,
                    "evaluable": True,
                    "satisfaction_percent": 100.0 if observed > 0 else 0.0,
                    "status": "satisfied" if observed > 0 else "unsatisfied",
                    "evidence_objects": evidence,
                }
            )
        return elements

    @staticmethod
    def _parse_any_object_label(raw_label: str, raw_value: str = ANY_VALUE) -> dict[str, Any]:
        """Split a free-form D key into concept and resolve its Boolean state.

        ``$Any$Yes`` and ``$Any$No`` are authoritative. Bare ``$Any$`` keeps
        backward compatibility by deriving polarity from a key such as
        ``not rain``.
        """
        # Preserve '/' and '|' until alternatives are split; _norm would erase
        # them and turn "rain/storm" into one unrelated phrase "rain storm".
        surface = re.sub(
            r"\s+", " ", raw_label.casefold().replace("_", " ").replace("-", " ")
        ).strip()
        match = _NEGATION_PREFIX_RE.match(surface)
        key_negative = match is not None
        key_has_explicit_polarity = match is not None
        base = surface[match.end() :] if match is not None else surface
        if base.startswith("non "):
            key_negative, key_has_explicit_polarity, base = True, True, base[4:].strip()
        if raw_value == ANY_YES:
            negative = False
            polarity_source = "value"
        elif raw_value == ANY_NO:
            negative = True
            polarity_source = "value"
        else:
            negative = key_negative
            polarity_source = "legacy_key"
        alternatives = [
            _canonical(part) for part in re.split(r"\s*(?:/|\|)\s*", base) if _canonical(part)
        ]
        return {
            "raw_label": raw_label,
            "base_phrase": alternatives[0] if alternatives else _canonical(base),
            "alternatives": alternatives or [_canonical(base)],
            "negative": negative,
            "state": "No" if negative else "Yes",
            "detected_value": raw_value,
            "polarity_source": polarity_source,
            "key_polarity_conflict": (
                raw_value in {ANY_YES, ANY_NO}
                and key_has_explicit_polarity
                and key_negative != negative
            ),
        }

    def _any_phrase_similarity(self, phrase: str, base_phrase: str) -> tuple[float, str]:
        """Map a natural phrase to an $Any$ concept using text and AI meaning."""
        q = _canonical(phrase)
        base = _canonical(base_phrase)
        if not q or not base:
            return 0.0, "none"
        padded = f" {q} "
        if q == base or f" {base} " in padded:
            return 1.0, "exact_any_object"

        tokens = [
            token
            for token in q.split()
            if token not in _NEGATION_WORDS
            and token not in {"a", "an", "the", "of", "is", "are", "was", "were"}
        ]
        base_width = max(1, len(base.split()))
        windows = []
        for width in range(max(1, base_width - 1), min(len(tokens), base_width + 2) + 1):
            windows.extend(" ".join(tokens[i : i + width]) for i in range(len(tokens) - width + 1))
        lexical = max(
            (self._strict_fuzzy(window, base) for window in windows),
            default=self._strict_fuzzy(q, base),
        )
        score, method = float(lexical), "fuzzy_any_object"
        if self.semantic_model is not None:
            vectors = self._encode_semantic(
                [phrase, base_phrase],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype(np.float32)
            semantic = float(vectors[0] @ vectors[1])
            hybrid = 0.75 * semantic + 0.25 * lexical
            if hybrid > score:
                score, method = hybrid, "semantic_any_object"
        return score, method

    @staticmethod
    def _query_phrase_is_negative(text: str) -> bool:
        normalized = _norm(text)
        tokens = normalized.split()
        count = sum(token in (_NEGATION_WORDS | {"non"}) for token in tokens)
        count += sum(phrase in normalized for phrase in ("absence of", "lack of", "free of"))
        count += sum(
            word not in {"not", "no"} for word in re.findall(r"\b(\w+)\s+free\b", normalized)
        )
        count += len(re.findall(r"n['’]t\b", text, re.IGNORECASE))
        return bool(count % 2)

    def _match_phrase_to_any(
        self,
        phrase: str,
        any_specs: list[dict[str, Any]],
        threshold: float | None = None,
    ) -> dict[str, Any] | None:
        threshold = self.thresholds.any_match if threshold is None else threshold
        candidates = []
        for spec in any_specs:
            for alternative in spec.get("alternatives", [spec["base_phrase"]]):
                score, method = self._any_phrase_similarity(phrase, alternative)
                if score >= threshold:
                    candidates.append((score, method, alternative, spec))
        if not candidates:
            return None
        score, method, alternative, spec = max(candidates, key=lambda x: x[0])
        return {
            **spec,
            "matched_base_phrase": alternative,
            "mapping_score": round(float(score), 6),
            "mapping_method": method,
        }

    def _find_unquantified_any_mentions(
        self,
        query: str,
        any_specs: list[dict[str, Any]],
        consumed_raw_labels: set[str],
        constraints: list[QuantityConstraint],
    ) -> list[dict[str, Any]]:
        """Find $Any$ concepts mentioned outside parsed quantity constraints."""
        clauses = []
        for part in re.split(r"\s*(?:[,;]|\band\b|\bbut\b|\bor\b)\s*", query, flags=re.IGNORECASE):
            # Quantity constraints have already been evaluated above. Search
            # only the words left over, so "many car" cannot turn into the
            # weather condition "clear" by fuzzy spelling similarity.
            residual = _canonical(part)
            for constraint in constraints:
                for phrase in (constraint.object_phrase, constraint.surface_quantity):
                    phrase = _canonical(phrase)
                    if phrase:
                        residual = re.sub(
                            rf"(?<!\w){re.escape(phrase)}(?!\w)", " ", residual, count=1
                        )
            residual = re.sub(r"\s+", " ", residual).strip()
            if residual:
                clauses.append(residual)
        mentions = []
        for spec in any_specs:
            if spec["raw_label"] in consumed_raw_labels:
                continue
            best = None
            for clause in clauses:
                for alternative in spec.get("alternatives", [spec["base_phrase"]]):
                    score, method = self._any_phrase_similarity(clause, alternative)
                    candidate = (score, clause, method, alternative)
                    if best is None or candidate[0] > best[0]:
                        best = candidate
            if best is None or best[0] < self.thresholds.any_match:
                continue
            score, clause, method, alternative = best
            mentions.append(
                {
                    **spec,
                    "query_text": clause,
                    "matched_base_phrase": alternative,
                    "query_negative": self._query_phrase_is_negative(clause),
                    "mapping_score": round(float(score), 6),
                    "mapping_method": method,
                }
            )
        return mentions

    def score(self, *args, **kwargs):
        try:
            return self._score_impl(*args, **kwargs)
        except _SemanticMappingUnavailable as exc:
            LOG.warning("score.nlp_embedding.fallback error=%s", exc)
            self.semantic_model = None
            self.semantic_error = str(exc)
            return self._score_impl(*args, **kwargs)

    def _score_impl(
        self,
        query: str | dict[str, Any],
        detected: dict[str, int | float | str],
        threshold: float,
        extra_type_penalty: float,
        extra_count_penalty: float,
        quantity_score_strength: float,
        quantity_log_tolerance: float,
        quantity_modifier_match_threshold: float,
        object_expansion_threshold: float,
        max_expanded_objects: int | None,
        penalize_unmentioned_objects: bool,
        scene_fallback: bool,
        scene_verbose: bool,
        scene_k: int,
        scene_seed: int,
        scene_temperature: float,
        scene_deterministic: bool,
        scene_cache_path: str | Path | None,
        scene_checkpoint: str | None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        LOG.info(
            "score.start mode=%s detected=%s scene_fallback=%s",
            "DNew" if isinstance(query, dict) else "text",
            detected,
            scene_fallback,
        )
        if isinstance(query, dict):
            query, constraints, saved_selector = _read_dnew(
                query, threshold, quantity_modifier_match_threshold
            )
        elif isinstance(query, str) and query.strip():
            saved_selector = None
            constraints = self.extract_constraints(
                query, threshold, quantity_modifier_match_threshold
            )
        else:
            raise ValueError("Q must be a non-empty string or a DNew dictionary")
        LOG.info(
            "score.constraints query=%r count=%d constraints=%s",
            query,
            len(constraints),
            [asdict(c) for c in constraints],
        )
        dnew = _make_dnew(query, constraints, threshold, quantity_modifier_match_threshold)
        if saved_selector is not None:
            dnew["scene_selector"] = saved_selector
        if not isinstance(detected, dict):
            raise TypeError("detected_objects must be a dictionary")
        invalid_values = [
            value
            for value in detected.values()
            if not (
                (isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0)
                or value in ANY_VALUES
            )
        ]
        if invalid_values:
            raise ValueError(
                f"Every D value must be a non-negative number or one of {sorted(ANY_VALUES)!r}"
            )

        numeric_detected = {
            name: value
            for name, value in detected.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        any_specs = [
            self._parse_any_object_label(name, value)
            for name, value in detected.items()
            if value in ANY_VALUES
        ]

        query_maps = self.map_labels((x.object_phrase for x in constraints), threshold)
        d_names = list(numeric_detected)
        d_maps = self.map_labels(d_names, threshold)
        LOG.info("score.mapping query=%s detected=%s", query_maps, d_maps)

        # Convert D into canonical per-label counts. Comparison groups are metadata
        # for diagnostics only; semantic concept membership decides aggregation.
        label_counts: dict[str, float] = {}
        ignored_d_keys = []
        for name, mapped in zip(d_names, d_maps):
            if not mapped["accepted"]:
                ignored_d_keys.append(name)
                continue
            label = mapped["label"]
            label_counts[label] = label_counts.get(label, 0.0) + float(numeric_detected[name])

        confidence_weight = {"high": 1.0, "medium": 0.8, "low": 0.6}
        weighted_similarity = weighted_log_similarity = total_weight = 0.0
        covered_labels: set[str] = set()

        # Object mentions still matter even when a nearby number is an ordinal or
        # ID, e.g. "car 1, bus 2". Such numbers are not count constraints, but car
        # and bus must not be classified as extra detector objects.
        padded_query = f" {_canonical(query)} "
        for label in label_counts:
            aliases = self.surface_aliases_by_label[label]
            if any(f" {alias} " in padded_query for alias in aliases):
                covered_labels.add(label)

        details = []
        consumed_any_labels: set[str] = set()
        for constraint, mapped in zip(constraints, query_maps):
            weight = confidence_weight.get(constraint.confidence, 0.7)
            any_match = self._match_phrase_to_any(constraint.object_phrase, any_specs)
            if (
                any_match is not None
                and mapped["accepted"]
                and mapped["method"] in {"exact", "head_noun", "natural_alias"}
                and any_match["mapping_method"] != "exact_any_object"
            ):
                # An exact numeric YOLO label takes precedence over an unrelated
                # fuzzy $Any$ match, e.g. car -> clear (similarity 0.75).
                LOG.info(
                    "score.any_collision ignored object=%r numeric_label=%r any_label=%r",
                    constraint.object_phrase,
                    mapped["label"],
                    any_match["raw_label"],
                )
                any_match = None
            if any_match is not None:
                query_negative = (
                    constraint.minimum == 0 and constraint.maximum == 0
                ) != constraint.negated_quantity
                polarity_match = query_negative == bool(any_match["negative"])
                quantity_similarity = 1.0 if polarity_match else 0.0
                expected_any_value = ANY_NO if query_negative else ANY_YES
                detected_any_value = any_match["detected_value"]
                consumed_any_labels.add(any_match["raw_label"])
                evidence = [
                    {
                        "label": any_match["raw_label"],
                        "count": detected_any_value,
                        "method": any_match["mapping_method"],
                        "mapping_score": any_match["mapping_score"],
                        "contribution_in_query_units": detected_any_value,
                    }
                ]
                weighted_similarity += weight * quantity_similarity
                weighted_log_similarity += weight * math.log(max(quantity_similarity, 1e-12))
                total_weight += weight
                details.append(
                    {
                        "quantity_text": constraint.surface_quantity,
                        "mapped_quantity_phrase": constraint.mapped_quantity_phrase,
                        "quantity_mapping_method": "any_value_polarity",
                        "quantity_mapping_score": 1.0,
                        "object_text": constraint.object_phrase,
                        "mapped_label": any_match["matched_base_phrase"],
                        "object_mapping_score": any_match["mapping_score"],
                        "object_mapping_method": any_match["mapping_method"],
                        "matched_natural_alias": None,
                        "matched_head_noun": any_match["matched_base_phrase"],
                        "comparison_group": "any_value",
                        "expected_range_in_group_units": [
                            expected_any_value,
                            expected_any_value,
                        ],
                        "observed_group_value": detected_any_value,
                        "quantity_similarity": quantity_similarity,
                        "missing_required_object": not polarity_match,
                        "expanded_detected_objects": evidence,
                        "any_value_match": True,
                        "query_negative": query_negative,
                        "detected_negative": bool(any_match["negative"]),
                        "detected_state": any_match["state"],
                        "polarity_match": polarity_match,
                    }
                )
                continue
            if not mapped["accepted"]:
                quantity_similarity = 0.0
                observed = 0.0
                group = None
                missing_required = constraint.minimum > 0
            else:
                relation = self.relations[mapped["label"]]
                group = relation["comparison_group"]
                exact_zero = (
                    constraint.minimum == 0
                    and constraint.maximum == 0
                    and not constraint.negated_quantity
                )
                covered_labels.add(mapped["label"])
                expanded_objects = self._expand_to_detected_labels(
                    mapped["label"],
                    constraint.object_phrase,
                    label_counts,
                    object_expansion_threshold,
                    max_expanded_objects,
                    constraint.range_type,
                    exact_zero=exact_zero,
                )
                for expanded in expanded_objects:
                    covered_labels.add(expanded["label"])
                observed = sum(x["contribution_in_query_units"] for x in expanded_objects)
                # Natural-language counts refer to instances unless the query
                # explicitly asks for an equivalent unit.  A bus is one bus, not
                # four buses merely because its traffic PCE weight is four.
                quantity_similarity, _ = self._quantity_constraint_score(
                    constraint, observed, quantity_log_tolerance
                )
                missing_required = observed == 0 and (
                    (constraint.minimum > 0 and not constraint.negated_quantity)
                    or (
                        constraint.minimum == 0
                        and constraint.maximum == 0
                        and constraint.negated_quantity
                    )
                )

            weighted_similarity += weight * quantity_similarity
            weighted_log_similarity += weight * math.log(max(quantity_similarity, 1e-12))
            total_weight += weight
            # Quantity mismatch, including a required object being absent, belongs
            # exclusively to score_A. It must never increase penalty_score.

            details.append(
                {
                    "quantity_text": constraint.surface_quantity,
                    "mapped_quantity_phrase": constraint.mapped_quantity_phrase,
                    "quantity_mapping_method": constraint.quantity_mapping_method,
                    "quantity_mapping_score": constraint.quantity_mapping_score,
                    "object_text": constraint.object_phrase,
                    "mapped_label": mapped["label"] if mapped["accepted"] else None,
                    "object_mapping_score": mapped["score"],
                    "object_mapping_method": mapped["method"],
                    "matched_natural_alias": mapped.get("matched_alias"),
                    "matched_head_noun": mapped.get("matched_head"),
                    "comparison_group": group,
                    "expected_range_in_group_units": (
                        self._quantity_constraint_score(
                            constraint, observed, quantity_log_tolerance
                        )[1]
                        if constraint.negated_quantity
                        else [constraint.minimum, constraint.maximum]
                    ),
                    "negated_quantity": constraint.negated_quantity,
                    "observed_group_value": observed,
                    "quantity_similarity": round(quantity_similarity, 6),
                    "missing_required_object": missing_required,
                    "expanded_detected_objects": expanded_objects if mapped["accepted"] else [],
                }
            )

        # $Any$ objects can also be requested without an explicit quantity,
        # e.g. "rain", "heavy rain", "not rainy", or a misspelling such as
        # "rian". They become boolean semantic constraints.
        any_mentions = self._find_unquantified_any_mentions(
            query, any_specs, consumed_any_labels, constraints
        )
        for mention in any_mentions:
            polarity_match = bool(mention["query_negative"]) == bool(mention["negative"])
            any_similarity = 1.0 if polarity_match else 0.0
            expected_any_value = ANY_NO if mention["query_negative"] else ANY_YES
            detected_any_value = mention["detected_value"]
            weighted_similarity += any_similarity
            weighted_log_similarity += math.log(max(any_similarity, 1e-12))
            total_weight += 1.0
            consumed_any_labels.add(mention["raw_label"])
            details.append(
                {
                    "display_text": mention["query_text"],
                    "element_type": "any_object_condition",
                    "quantity_text": ANY_VALUE,
                    "mapped_quantity_phrase": ANY_VALUE,
                    "quantity_mapping_method": "any_value_polarity",
                    "quantity_mapping_score": 1.0,
                    "object_text": mention["matched_base_phrase"],
                    "mapped_label": mention["matched_base_phrase"],
                    "object_mapping_score": mention["mapping_score"],
                    "object_mapping_method": mention["mapping_method"],
                    "matched_natural_alias": None,
                    "matched_head_noun": mention["matched_base_phrase"],
                    "comparison_group": "any_value",
                    "expected_range_in_group_units": [
                        expected_any_value,
                        expected_any_value,
                    ],
                    "observed_group_value": detected_any_value,
                    "quantity_similarity": any_similarity,
                    "missing_required_object": not polarity_match,
                    "expanded_detected_objects": [
                        {
                            "label": mention["raw_label"],
                            "count": detected_any_value,
                            "method": mention["mapping_method"],
                            "mapping_score": mention["mapping_score"],
                            "contribution_in_query_units": detected_any_value,
                        }
                    ],
                    "any_value_match": True,
                    "query_negative": bool(mention["query_negative"]),
                    "detected_negative": bool(mention["negative"]),
                    "detected_state": mention["state"],
                    "polarity_match": polarity_match,
                }
            )

        # Penalize detector objects not requested by Q. Each new type contributes
        # a fixed amount; its count adds a slower log-scaled amount. Therefore ten
        # different unwanted types hurt more than one unwanted type with count 10.
        extra_detected_objects = []
        extra_penalty_mass = 0.0
        for label, count in label_counts.items():
            relation = self.relations[label]
            group = relation["comparison_group"]
            if label in covered_labels or count <= 0:
                continue
            contribution = extra_type_penalty + extra_count_penalty * math.log1p(count)
            extra_penalty_mass += contribution
            extra_detected_objects.append(
                {
                    "label": label,
                    "count": count,
                    "comparison_group": group,
                    "penalty_mass": round(contribution, 6),
                }
            )

        # Unknown/unaccepted D keys are conservatively treated as extra too.
        for raw_name in ignored_d_keys:
            count = float(detected[raw_name])
            if count <= 0:
                continue
            contribution = extra_type_penalty + extra_count_penalty * math.log1p(count)
            extra_penalty_mass += contribution
            extra_detected_objects.append(
                {
                    "label": raw_name,
                    "count": count,
                    "comparison_group": None,
                    "penalty_mass": round(contribution, 6),
                }
            )
        # penalty_score is defined exclusively by surplus objects in D.
        # A search query is normally a partial description.  Unmentioned scene
        # objects are neutral unless the caller explicitly opts into exhaustive
        # matching.  Explicit negatives ("no cars") were already scored above.
        penalty_mass = extra_penalty_mass if penalize_unmentioned_objects else 0.0

        # Once selected, Qwen is authoritative; errors must not silently switch scorers.
        scene_inference = None
        scene_fallback_error = None
        scene_selector_cache_hit = False
        coverage = assess_query_coverage(query, constraints, query_maps)
        routing_reasons = []
        if not constraints:
            routing_reasons.append("no_constraints")
        if any(not m["accepted"] for m in query_maps):
            routing_reasons.append("unmapped_constraint")
        if self.qwen_on_unhandled_requirements and coverage["has_unhandled_requirements"]:
            routing_reasons.append("unhandled_query_requirements")
        fallback_needed = scene_fallback and bool(routing_reasons)
        query_routing = {
            "policy_version": ROUTING_POLICY_VERSION,
            "selected_path": "qwen" if fallback_needed else "nlp",
            "scene_fallback_enabled": scene_fallback,
            "coverage_check_enabled": self.qwen_on_unhandled_requirements,
            "reasons": routing_reasons,
            **coverage,
        }
        LOG.info("score.routing %s", query_routing)
        if fallback_needed:
            try:
                # A selection only depends on Q, the model/resources and these
                # options; the observations in D are applied independently below.
                scene_config = {
                    "selector_version": 21,
                    "prompt_sha256": scene_prompt_fingerprint(),
                    "routing_policy_version": ROUTING_POLICY_VERSION,
                    "thresholds": asdict(self.thresholds),
                    "k": scene_k,
                    "seed": scene_seed,
                    "temperature": scene_temperature,
                    "deterministic": scene_deterministic,
                    "checkpoint": str(Path(scene_checkpoint).resolve())
                    if scene_checkpoint
                    else None,
                    "checkpoint_mtime_ns": (
                        Path(scene_checkpoint).stat().st_mtime_ns
                        if scene_checkpoint and Path(scene_checkpoint).is_file()
                        else None
                    ),
                    "relations_path": str(self.relations_path.resolve()),
                    "relations_mtime_ns": self.relations_path.stat().st_mtime_ns,
                    "quantities_path": str(self.quantities_path.resolve()),
                    "quantities_mtime_ns": self.quantities_path.stat().st_mtime_ns,
                    "generator_model": SCENE_GENERATOR_MODEL,
                    "embedding_model": SCENE_EMBEDDING_MODEL,
                }
                use_saved = saved_selector is not None and saved_selector["config"] == scene_config
                scene_inference = self._infer_scene_labels(
                    query,
                    label_counts,
                    any_states={
                        name: value for name, value in detected.items() if value in ANY_VALUES
                    },
                    k=scene_k,
                    seed=scene_seed,
                    temperature=scene_temperature,
                    deterministic=scene_deterministic,
                    cache_path=scene_cache_path,
                    checkpoint=scene_checkpoint,
                    selection_cache=saved_selector if use_saved else None,
                )
                dnew["scene_selector"] = {
                    "config": scene_config,
                    **scene_inference["selection_cache"],
                }
                scene_selector_cache_hit = use_saved
                LOG.info(
                    "score.fallback.done cache_hit=%s similarity=%s elapsed=%.3fs",
                    use_saved,
                    scene_inference["scene_similarity"],
                    time.perf_counter() - started,
                )
            except (InterpretationFailed, InterpretationUnavailable):
                raise
            except (
                ImportError,
                OSError,
                RuntimeError,
                ValueError,
                KeyError,
                TypeError,
            ) as exc:
                scene_fallback_error = f"{type(exc).__name__}: {exc}"
                LOG.exception("score.fallback.failed query=%r", query)
                raise RuntimeError(
                    f"Qwen scene interpretation failed: {scene_fallback_error}"
                ) from exc

        # Legacy negation rules apply only when Qwen was not selected.
        # Once Qwen runs, its interpretation (including negation) is authoritative.
        negated_scene_element = None
        if scene_inference is None and self._negated_scene_rule(query) is not None:
            candidate = self._scene_factor_element(query, label_counts, quantity_log_tolerance)
            if candidate is not None and candidate.get("negated") and candidate.get("evaluable"):
                negated_scene_element = candidate
                scene_value = float(candidate["satisfaction_percent"]) / 100.0
                weighted_similarity += scene_value
                weighted_log_similarity += math.log(max(scene_value, 1e-12))
                total_weight += 1.0
        if scene_inference is not None:
            scene_inference["used_for_scoring"] = True

        arithmetic_similarity = weighted_similarity / max(total_weight, 1e-12)
        # Weighted geometric mean behaves like a soft AND: one badly violated
        # object constraint cannot be hidden by several perfect constraints.
        similarity = math.exp(weighted_log_similarity / total_weight) if total_weight > 0 else 0.0
        explicit_similarity = similarity
        scene_grounding = None
        if scene_inference is not None:
            similarity = float(scene_inference["scene_similarity"])
            if not math.isfinite(similarity) or not 0 <= similarity <= 1:
                raise ValueError("Qwen scene similarity must be finite and in [0, 1]")
        penalty = 1.0 - math.exp(-penalty_mass / 2.0)
        # Kept as a diagnostic/backward-compatible field only. score_A below
        # deliberately does NOT use penalty: extras in D belong to the separate
        # penalty channel and must not corrupt quantity agreement.
        unsigned_combined = similarity * (1.0 - penalty)

        if total_weight > 0:
            # Signed quantity evidence is in [-1,1], then scaled as an additive
            # correction to model B's [0,1] predicted_score. Default strength
            # 0.5 gives A the same total span (1.0) as B. Penalty is intentionally
            # excluded: it is returned independently for downstream fusion.
            score_a = quantity_score_strength * (2.0 * explicit_similarity - 1.0)
        else:
            # With no quantity evidence, A abstains even if D has extra objects;
            # those extras affect penalty_score only.
            score_a = 0.0
        score_a = max(-quantity_score_strength, min(quantity_score_strength, score_a))

        for item in details:
            item["signed_quantity_score"] = round(2.0 * item["quantity_similarity"] - 1.0, 6)

        # Skip the legacy explainer when Qwen supplies the query interpretation.
        query_elements = (
            []
            if scene_inference is not None
            else self._build_query_elements(query, details, label_counts, quantity_log_tolerance)
        )
        if scene_inference is not None and negated_scene_element is None:
            # Explanations follow the selected Qwen interpretation.
            # Legacy NLP constraints remain available in details for diagnostics.
            query_elements = []
            for feature in scene_inference["features"]:
                query_elements.append(
                    {
                        "text": feature["description"],
                        "element_type": "inferred_scene_preference",
                        "object_phrase": feature["object_hint"],
                        "mapped_objects": [x["label"] for x in feature["candidates"]],
                        "mapping_method": "qwen_scene_generation_and_embedding_retrieval",
                        "evaluable": True,
                        "satisfaction_percent": round(100 * feature["preference_score"], 2),
                        "status": "satisfied"
                        if feature["preference_score"] >= self.thresholds.satisfied_score
                        else (
                            "partially_satisfied"
                            if feature["preference_score"] > 0
                            else "unsatisfied"
                        ),
                        "evidence_objects": [
                            x
                            for x in feature["candidates"]
                            if x["count"] > 0 and x["eligible_for_evidence"]
                        ],
                    }
                )
        evaluated_element_scores = [
            float(item["satisfaction_percent"])
            for item in query_elements
            if item.get("evaluable") and item.get("satisfaction_percent") is not None
        ]

        result = {
            "DNew": dnew,
            "query_routing": query_routing,
            "similarity_score": round(similarity, 6),
            "arithmetic_similarity_debug": round(arithmetic_similarity, 6),
            "constraint_aggregation": "qwen_weighted_mean"
            if scene_inference is not None
            else "weighted_geometric_mean",
            "penalty_score": round(penalty, 6),
            "unsigned_combined_score": round(unsigned_combined, 6),
            "penalty_adjusted_similarity": round(unsigned_combined, 6),
            "signed_similarity_score": round(2.0 * explicit_similarity - 1.0, 6)
            if total_weight > 0
            else 0.0,
            "score_A": round(score_a, 6),
            "final_score": round(similarity, 6),
            "score_range": [0.0, 1.0],
            "score_A_range": [-quantity_score_strength, quantity_score_strength],
            "quantity_score_strength": quantity_score_strength,
            "quantity_log_tolerance": quantity_log_tolerance,
            "details": details,
            "query_elements": query_elements,
            "query_elements_summary": {
                "total_elements": len(query_elements),
                "evaluated_elements": len(evaluated_element_scores),
                "unevaluable_elements": len(query_elements) - len(evaluated_element_scores),
                "mean_satisfaction_percent": (
                    round(sum(evaluated_element_scores) / len(evaluated_element_scores), 2)
                    if evaluated_element_scores
                    else None
                ),
            },
            "extra_detected_objects": extra_detected_objects,
            "extra_detector_penalty_mass": round(extra_penalty_mass, 6),
            "penalize_unmentioned_objects": penalize_unmentioned_objects,
            "ignored_detector_keys": ignored_d_keys,
            "any_value_objects": any_specs,
            "matched_any_value_objects": sorted(consumed_any_labels),
            "mapping_backend": self.backend,
            "semantic_backend_error": self.semantic_error,
            "scene_inference": scene_inference,
            "scene_grounding": scene_grounding,
            "scene_selector_cache_hit": scene_selector_cache_hit,
            "scene_selection_used_for_scoring": (
                scene_inference["used_for_scoring"] if scene_inference is not None else False
            ),
            "scene_fallback_error": scene_fallback_error,
            "qwen_inferred_objects": [
                {
                    "object_hint": f["object_hint"],
                    "family": f["family"],
                    "quantity": f["quantity"],
                    "preference_score": f["preference_score"],
                    "yoloe_labels": [x["label"] for x in f["candidates"]],
                    "matched_in_D": [
                        x["label"]
                        for x in f["candidates"]
                        if x["count"] > 0 and x["eligible_for_evidence"]
                    ],
                }
                for f in scene_inference["features"]
            ]
            if scene_inference is not None
            else [],
        }
        if scene_verbose:
            LOG.info("Qwen inferred objects:")
            for item in result["qwen_inferred_objects"]:
                LOG.info(
                    "  %s (%s, quantity=%s) -> YOLOE %s; present in D: %s",
                    item["object_hint"],
                    item["family"],
                    item["quantity"],
                    item["yoloe_labels"],
                    item["matched_in_D"],
                )
            if scene_inference is not None:
                LOG.info(
                    "Qwen selection used for scoring: %s",
                    scene_inference["used_for_scoring"],
                )
            if scene_fallback_error:
                LOG.info("Scene fallback error: %s", scene_fallback_error)
        LOG.info(
            "score.done similarity=%s constraints=%d fallback=%s used=%s error=%s elapsed=%.3fs",
            result["similarity_score"],
            len(constraints),
            scene_inference is not None,
            result["scene_selection_used_for_scoring"],
            scene_fallback_error,
            time.perf_counter() - started,
        )
        if total_weight == 0:
            result["warning"] = (
                "No explicit quantity constraint; similarity is based on inferred scene preferences."
                if scene_inference is not None
                else "No quantity-object or $Any$ semantic constraint was found; only extra-object penalty was evaluated."
            )
        return result
