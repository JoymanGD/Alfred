"""Typed intent decisions using decider-4b v3 Q4_K_M, with v2.1 as the installed fallback."""

import threading
from pathlib import Path
from typing import Any


# Confirmations and power actions need at least this probability. Settings may only raise it.
MIN_SENSITIVE_PROBABILITY = 0.8


class IntentDecider:
    def __init__(self, model_id: str, gguf_file: str, n_ctx: int = 4096, fallback_gguf_file: str = "",
                 sensitive_probability: float = MIN_SENSITIVE_PROBABILITY):
        self.model_id = model_id
        self.gguf_file = gguf_file
        self.n_ctx = n_ctx
        self.fallback_gguf_file = fallback_gguf_file
        self.sensitive_probability = max(MIN_SENSITIVE_PROBABILITY, sensitive_probability)
        self._model = None
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is None:
            from decider.infer import Decider

            source = self.model_id
            gguf_file = self.gguf_file
            if Path(gguf_file).is_file():
                source, gguf_file = gguf_file, None
            elif not Path(source).is_dir():
                from huggingface_hub.constants import HF_HUB_CACHE

                snapshots = (
                    Path(HF_HUB_CACHE)
                    / f"models--{source.replace('/', '--')}"
                    / "snapshots"
                )
                cached = self._cached_snapshot(snapshots, gguf_file)
                if cached is None and self.fallback_gguf_file:
                    cached = self._cached_snapshot(snapshots, self.fallback_gguf_file)
                    if cached is not None:
                        print(f"[ROUTER] {gguf_file} is not installed; using {self.fallback_gguf_file}. "
                              "Run setup_models.bat to download it.")
                        gguf_file = self.gguf_file = self.fallback_gguf_file
                if cached is not None:
                    source = str(cached)
                    print(f"[ROUTER] Using cached Decider snapshot: {source}")
                    if not (cached / "decider_config.json").is_file():
                        print("[ROUTER] decider_config.json is missing, so probabilities are not calibrated.")

            self._model = Decider(
                source,
                gguf_file=gguf_file,
                gguf_options={"n_ctx": self.n_ctx},
            )
        return self._model

    @staticmethod
    def _cached_snapshot(snapshots: Path, gguf_file: str) -> Path | None:
        # The calibration temperatures differ between versions, so weights and config must share a folder.
        folders = [
            folder for folder in snapshots.iterdir()
            if (folder / gguf_file).is_file() and (folder / "tokenizer.json").is_file()
        ] if snapshots.is_dir() else []
        return max(folders, key=lambda folder: folder.stat().st_mtime, default=None)

    def warmup(self):
        with self._lock:
            self._get_model()
        print(f"[ROUTER] Decider ready: {self.model_id}, {self.gguf_file}")

    def choose(
        self,
        subject: dict[str, Any],
        question: str,
        criteria: dict[str, str],
        sensitive_choices=(),
    ) -> str:
        answer, probability = self.decide(subject, question, criteria)
        if answer in sensitive_choices and probability < self.sensitive_probability:
            raise ValueError(f"Low confidence for sensitive action {answer!r}: {probability:.3f}")
        return answer

    def decide(self, subject: dict[str, Any], question: str, criteria: dict[str, str]) -> tuple[str, float]:
        """Return the chosen option and its calibrated probability."""
        with self._lock:
            result = self._get_model().system_one(
                subject,
                {"decision": {"type": "choice", "instructions": question, "criteria": criteria}},
                max_state_tokens=max(256, self.n_ctx - 512),
            )
        decision = result["answers"]["decision"]
        answer = decision["choice"]
        if answer not in criteria:
            raise ValueError(f"Decider returned an unknown choice: {answer!r}")
        return answer, float(decision.get("x_p_max", 0))
