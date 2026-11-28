"""Read-only resource inspection; does not create keys, databases or download models."""

from __future__ import annotations

import importlib.util

from rse.config import AppConfig


class ProjectInspector:
    def __init__(self, config):
        self.config = config

    def inspect(self):
        p = self.config.paths
        checks = []
        required = [
            p.quantities,
            p.relations,
            p.yolo_classes,
            p.yolo_model,
            p.temporal_model / "temporal_config.json",
            p.temporal_model / "heads.pt",
            p.temporal_model / "encoder",
            p.temporal_model / "tokenizer",
            p.client,
        ]
        for path in required:
            checks.append({"item": str(path), "ok": path.exists(), "required": True})
        for module in [
            "pydantic_settings",
            "sqlalchemy",
            "alembic",
            "filelock",
            "httpx",
            "cachetools",
            "fastapi",
            "uvicorn",
            "cryptography",
            "numpy",
            "requests",
            "PIL",
            "cv2",
            "yt_dlp",
            "ultralytics",
            "torch",
            "transformers",
            "sentence_transformers",
            "rapidfuzz",
            "certifi",
            "accelerate",
            "lmformatenforcer",
            "jsonschema",
        ]:
            checks.append(
                {
                    "item": f"Python package: {module}",
                    "ok": importlib.util.find_spec(module) is not None,
                    "required": True,
                }
            )
        for path in [
            p.samples,
            p.locations,
            p.admins,
            p.admin_key,
            p.scene_cache,
            p.onemap_token,
            p.onemap_credentials,
        ]:
            checks.append({"item": str(path), "ok": path.exists(), "required": False})
        if p.yolo_classes.is_file():
            from rse.capture.inference import load_yolo_classes

            try:
                load_yolo_classes(p.yolo_classes)
                checks.append(
                    {
                        "item": "YOLO manifest schema/original class IDs",
                        "ok": True,
                        "required": True,
                    }
                )
            except (ValueError, KeyError, TypeError) as exc:
                checks.append({"item": f"YOLO manifest: {exc}", "ok": False, "required": True})
        return checks

    def report(self):
        checks = self.inspect()
        for item in checks:
            state = (
                "OK"
                if item["ok"]
                else "MISSING"
                if item["required"]
                else "OPTIONAL / CREATED ON USE"
            )
            print(f"[{state}] {item['item']}")
        return not any(not item["ok"] and item["required"] for item in checks)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    args = parser.parse_args()
    raise SystemExit(0 if ProjectInspector(AppConfig.load(args.config)).report() else 1)
