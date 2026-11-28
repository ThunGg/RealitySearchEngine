"""One JSON contract shared by constrained decoding and post-generation validation."""

from __future__ import annotations


def object_schema(properties, required=None):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties) if required is None else required,
        "additionalProperties": False,
    }


QUANTITY_SCHEMA = {
    "anyOf": [
        object_schema({"mode": {"enum": ["more", "present", "absent"]}}),
        object_schema(
            {"mode": {"enum": ["less"]}, "require_presence": {"type": "boolean"}}, ["mode"]
        ),
        object_schema(
            {
                "mode": {"enum": ["range"]},
                "min_count": {"type": "integer", "minimum": 0},
                "max_count": {"anyOf": [{"type": "integer", "minimum": 0}, {"type": "null"}]},
            }
        ),
    ]
}
FEATURE_SCHEMA = object_schema(
    {
        "object": {"type": "string", "minLength": 1, "maxLength": 100},
        "quantity": QUANTITY_SCHEMA,
    }
)
NORMALIZED_SCHEMA = object_schema(
    {
        "parts": {
            "type": "array",
            "minItems": 1,
            "maxItems": 32,
            "items": object_schema(
                {
                    "text": {"type": "string", "minLength": 1},
                    "kind": {"enum": ["explicit", "scene"]},
                    "features": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 8,
                        "items": FEATURE_SCHEMA,
                    },
                }
            ),
        }
    }
)


SCENE_SCHEMA = object_schema(
    {
        "parts": {
            "type": "array",
            "minItems": 1,
            "maxItems": 32,
            "items": object_schema(
                {
                    "text": {"type": "string", "minLength": 1},
                    "kind": {"enum": ["explicit", "scene"]},
                    "alternatives": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 5,
                        "items": object_schema(
                            {
                                "features": {
                                    "type": "array",
                                    "minItems": 1,
                                    "maxItems": 8,
                                    "items": FEATURE_SCHEMA,
                                }
                            }
                        ),
                    },
                }
            ),
        }
    }
)


class OutputValidationError(ValueError):
    """A local validation failure rejects one alternative without regenerating."""

    def __init__(self, code, path, requirement):
        self.detail = {"code": code, "path": path, "requirement": requirement}
        super().__init__(f"{code} at {path}: {requirement}")


class InterpretationFailed(RuntimeError):
    code = "interpretation_failed"

    def __init__(self, attempts, reason):
        self.attempts, self.reason = attempts, reason
        super().__init__(f"Qwen interpretation failed after {attempts} generation(s): {reason}")


class InterpretationUnavailable(RuntimeError):
    code = "interpretation_unavailable"


def validate_schema(value, schema=None):
    from jsonschema import Draft202012Validator

    error = next(
        Draft202012Validator(NORMALIZED_SCHEMA if schema is None else schema).iter_errors(value),
        None,
    )
    if error is not None:
        path = "$" + "".join(
            f"[{p}]" if isinstance(p, int) else f".{p}" for p in error.absolute_path
        )
        raise OutputValidationError("INVALID_SCHEMA", path, error.message)
