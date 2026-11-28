from __future__ import annotations

from pathlib import Path
from threading import RLock


class TemporalPredictor:
    """One lazily loaded checkpoint per predictor, independent of training CLI."""

    def __init__(self, model_dir: Path, force_cpu: bool = False):
        self.model_dir = model_dir
        self.force_cpu = force_cpu
        self._state = None
        self._lock = RLock()

    def __call__(self, query: str) -> dict:
        from rse.runtime import prepare_runtime

        from .checkpoint import load_model
        from .inference import predict_query

        prepare_runtime()
        from .model import get_device

        with self._lock:
            if self._state is None:
                device = get_device(self.force_cpu)
                model, tokenizer, config = load_model(str(self.model_dir), device)
                self._state = model, tokenizer, config, device
            return predict_query(*self._state, query)
