"""Conservative query coverage: accepting a noun is not understanding its modifiers.

This is a safe-subset check, not a second NLP model. Only source spans explained
by supported quantity parsing and noun mapping are consumed. Anything remaining
(except narrowly defined request wrappers/punctuation/AND) goes to Qwen.
"""

from __future__ import annotations

import re
from typing import Any

from .common import _canonical

ROUTING_POLICY_VERSION = 1

# Explicitly reviewed noun substitutions. Other aliases may erase a role,
# attribute or counting unit (visitor->person, small watercraft->boat,
# group of people->person), so their successful noun mapping is not sufficient.
_TRUSTED_ALIASES = {
    "human": "person",
    "human being": "person",
    "individual": "person",
    "folk": "person",
    "kid": "child",
    "youngster": "child",
    "gentleman": "man",
    "lady": "woman",
    "automobile": "car",
    "auto": "car",
    "motorcar": "car",
    "cab": "taxi",
    "sofa": "couch",
    "settee": "couch",
}
_TOKEN = re.compile(r"\d+(?:\.\d+)?|[^\W\d_]+(?:['’][^\W\d_]+)?|[^\w\s]", re.UNICODE)
_PREFIX = re.compile(
    r"^\s*(?:please\b[\s,]+|"
    r"(?:(?:can|could|would)\s+you\s+)?(?:please\s+)?"
    r"(?:show|find)(?:\s+me)?\s+|"
    r"(?:search\s+for|look\s+for|i\s+want|i\s+would\s+like|"
    r"i\s+am\s+looking\s+for|i['’]m\s+looking\s+for)\s+)",
    re.IGNORECASE,
)
_SUFFIX = re.compile(r"(?:,?\s+please)[.!?]*\s*$", re.IGNORECASE)


def strip_request_wrapper(query: str) -> str:
    """Ignore only anchored request wording; never strip content words globally."""
    text = query.strip()
    while True:
        stripped = _PREFIX.sub("", text, count=1)
        if stripped == text:
            break
        text = stripped
    return _SUFFIX.sub("", text).strip()


def _tokens(text: str) -> list[str]:
    return [m.group().casefold().replace("’", "'") for m in _TOKEN.finditer(text)]


def assess_query_coverage(query: str, constraints, mappings) -> dict[str, Any]:
    text = strip_request_wrapper(query)
    matches = list(_TOKEN.finditer(text))
    words = _tokens(text)
    covered = [False] * len(words)
    claimed = [False] * len(words)
    issues: list[dict[str, Any]] = []

    for index, (constraint, mapping) in enumerate(zip(constraints, mappings)):
        if constraint.quantity_mapping_method not in {"exact", "comparative", "implicit_article"}:
            issues.append({"constraint_index": index, "reason": "unverified_quantity_mapping"})
            continue
        quantity = _tokens(constraint.surface_quantity)
        obj = _tokens(constraint.object_phrase)
        found = None
        # Align to the actual query, not a bag of words; repeated nouns must
        # not let one constraint consume a different clause's modifiers.
        for start in range(len(words)):
            qend = start + len(quantity)
            if not quantity or words[start:qend] != quantity:
                continue
            for ostart in range(qend, min(qend + 4, len(words) + 1)):
                if any(w not in {"of", "the", "a", "an"} for w in words[qend:ostart]):
                    break
                end = ostart + len(obj)
                if obj and words[ostart:end] == obj and not any(claimed[start:end]):
                    found = (start, qend, ostart, end)
                    break
            if found is not None:
                break
        if found is None:
            issues.append({"constraint_index": index, "reason": "constraint_alignment_failed"})
            continue
        start, qend, ostart, end = found
        claimed[start:end] = [True] * (end - start)
        covered[start:ostart] = [True] * (ostart - start)
        if not mapping["accepted"]:
            issues.append({"constraint_index": index, "reason": "unaccepted_object_mapping"})
            continue
        method = mapping["method"]
        if method in {"exact", "head_noun", "natural_alias"}:
            head = mapping.get("matched_head")
            if method == "natural_alias" and _TRUSTED_ALIASES.get(head) != mapping["label"]:
                issues.append({"constraint_index": index, "reason": "unverified_natural_alias"})
                continue
            noun_start = next(
                (j for j in range(len(obj)) if _canonical(" ".join(obj[j:])) == head),
                None,
            )
            if noun_start is None:
                issues.append({"constraint_index": index, "reason": "unverified_object_mapping"})
            else:
                covered[ostart + noun_start : end] = [True] * (len(obj) - noun_start)
        elif len(obj) == 1:
            # One-token spelling/semantic matches still use the configured
            # object threshold. Multiword guesses may hide attributes/relations.
            covered[ostart:end] = [True] * len(obj)
        else:
            issues.append({"constraint_index": index, "reason": "unverified_object_mapping"})

    # AND joins supported independent constraints. OR, NOT outside a parsed
    # quantity, and spatial/prepositional words are deliberately NOT ignored.
    evidence = covered.copy()
    for i, word in enumerate(words):
        if word in {"and", ",", ";"} and any(evidence[:i]) and any(evidence[i + 1 :]):
            covered[i] = True
    for i in range(len(words) - 1, -1, -1):
        if words[i] not in {".", "!", "?"}:
            break
        covered[i] = True

    unhandled = []
    start = None
    for i in range(len(words) + 1):
        if i < len(words) and not covered[i]:
            if start is None:
                start = i
        elif start is not None:
            unhandled.append(text[matches[start].start() : matches[i - 1].end()])
            start = None
    return {
        "normalized_request": text,
        "has_unhandled_requirements": bool(unhandled or issues),
        "unhandled_text": unhandled,
        "issues": issues,
    }
