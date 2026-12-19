"""Interchangeable speech recognition backends. Only one model is loaded at a time."""

from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from alfred.model_files import GIGAAM

GIGAAM_MODELS = {
    "gigaam-v4": "gigaam-v4-e2e-rnnt",
    "gigaam-multilingual": "gigaam-multilingual-v2-e2e-rnnt",
}
WHISPER_MODELS = {"whisper-turbo": "large-v3-turbo", "whisper": None}
BACKENDS = (*GIGAAM_MODELS, *WHISPER_MODELS)


@dataclass(frozen=True)
class ASRConfig:
    backend: str = "gigaam-v4"
    whisper_model: str = "small"
    whisper_compute_type: str = "float16"
    gigaam_quantization: str = "int8"
    gigaam_providers: tuple[str, ...] = ("CPUExecutionProvider",)
    gigaam_language: str = ""
    threads: int = 4
    hotwords: tuple[str, ...] = ()
    fallbacks: tuple[str, ...] = field(default=("whisper",))


class Heard(str):
    """Recognized text together with the words that the model was unsure of."""

    uncertain: tuple = ()


def uncertain_words(tokens, logprobs, below: float = 0.7) -> tuple:
    """Words with an improbable token, each with the probability of its weakest one."""
    words: list[list] = []
    for token, logprob in zip(tokens or (), logprobs or ()):
        if token.startswith(" ") or not words:
            words.append(["", 1.0])
        words[-1][0] += token
        # A doubtful comma says nothing about the word before it.
        if any(char.isalnum() for char in token):
            words[-1][1] = min(words[-1][1], math.exp(logprob))
    return tuple({"word": word.strip(), "confidence": round(sure, 2)} for word, sure in words if sure < below)


class ASRBackend(Protocol):
    name: str
    runs_on_cpu: bool

    def transcribe_text(self, audio: np.ndarray) -> str: ...


class GigaAMBackend:
    """GigaAM RNN-T through onnx-asr, with punctuation and normalization from its E2E head."""

    def __init__(self, name: str, config: ASRConfig):
        import onnxruntime
        from huggingface_hub import snapshot_download
        from onnx_asr import load_model

        self.name = name
        self.runs_on_cpu = config.gigaam_providers == ("CPUExecutionProvider",)
        # Only the installed snapshot is used, so a missing model fails at once instead of downloading.
        path = snapshot_download(GIGAAM[name].repo_id, revision=GIGAAM[name].revision, local_files_only=True)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = max(1, config.threads)
        self._language = config.gigaam_language if name == "gigaam-multilingual" else ""
        self._model = load_model(GIGAAM_MODELS[name], path, quantization=config.gigaam_quantization or None,
                                 sess_options=options, providers=list(config.gigaam_providers)).with_timestamps()

    def transcribe_text(self, audio: np.ndarray) -> str:
        options = {"language": self._language} if self._language else {}
        result = self._model.recognize(np.asarray(audio, dtype=np.float32), sample_rate=16_000, **options)
        heard = Heard(result.text.strip())
        heard.uncertain = uncertain_words(result.tokens, result.logprobs)
        return heard


class WhisperBackend:
    def __init__(self, name: str, config: ASRConfig):
        from faster_whisper import WhisperModel

        self.name = name
        model = WHISPER_MODELS[name] or config.whisper_model
        self._hotwords = ",".join(config.hotwords)
        self.runs_on_cpu = False
        try:
            self._model = WhisperModel(model, device="cuda", compute_type=config.whisper_compute_type)
        except (RuntimeError, ValueError) as exc:
            print(f"[ASR] CUDA load failed: {exc}. Loading Whisper on CPU.")
            self._model = WhisperModel(model, device="cpu", compute_type="int8")
            self.runs_on_cpu = True

    def transcribe_text(self, audio: np.ndarray) -> str:
        options = {"suppress_tokens": [-1]}
        if self._hotwords:
            options["hotwords"] = self._hotwords
        segments, _ = self._model.transcribe(audio, **options)
        return "".join(segment.text for segment in segments).strip()


def create_asr_backend(config: ASRConfig, loaders: dict | None = None) -> ASRBackend:
    """Load the chosen backend, or the first fallback that works."""
    if config.backend not in BACKENDS:
        raise ValueError(f"ALFRED_ASR_BACKEND must be one of {', '.join(BACKENDS)}, not {config.backend!r}")
    loaders = loaders or {**{name: GigaAMBackend for name in GIGAAM_MODELS},
                          **{name: WhisperBackend for name in WHISPER_MODELS}}
    order = list(dict.fromkeys((config.backend, *config.fallbacks)))
    error: Exception | None = None
    for name in order:
        try:
            print(f"[ASR] Loading {name}...")
            backend = loaders[name](name, config)
            print(f"[ASR] {name} ready.")
            return backend
        except Exception as exc:
            error = exc
            print(f"[ASR] {name} is unavailable: {exc}. Run setup_models.bat to install it.")
    raise RuntimeError(f"No speech recognition backend could be loaded: {error}")


class StableTranscript:
    """Separates the settled beginning of a partial transcript from its changing end.

    Two consecutive decodes have to agree on a word before it counts as stable.
    """

    def __init__(self):
        self._previous: list[str] = []
        self.stable = ""

    def update(self, text: str) -> str:
        words = text.split()
        agreed = 0
        for old, new in zip(self._previous, words):
            if _bare(old) != _bare(new):
                break
            agreed += 1
        self._previous = words
        self.stable = " ".join(words[:agreed])
        return self.stable


def _bare(word: str) -> str:
    return re.sub(r"\W", "", word).casefold()


# Words that leave a phrase open. A pause after them is hesitation, not the end of the turn.
_OPEN_ENDINGS = {
    "и", "а", "но", "или", "что", "чтобы", "если", "когда", "потому", "как", "в", "на", "с", "к", "по", "для", "из",
    "от", "до", "за", "о", "об", "у", "не", "то", "это", "мой", "эээ", "ну",
    "and", "or", "but", "that", "if", "when", "because", "the", "a", "an", "to", "of", "in", "on", "for", "with",
    "from", "at", "by", "my", "um", "uh", "is", "are",
}


def sounds_finished(text: str) -> bool:
    """Whether a shorter pause is enough. This only tunes timing; the Decider still judges the meaning."""
    stripped = text.rstrip()
    if len(stripped) < 2 or not stripped.endswith((".", "!", "?")) or stripped.endswith(("...", "…")):
        return False
    words = re.findall(r"\w+", stripped.casefold())
    return bool(words) and words[-1] not in _OPEN_ENDINGS


class Recognizer:
    """Runs recognition on one worker thread, so the microphone is read without pauses."""

    def __init__(self, transcribe):
        from concurrent.futures import ThreadPoolExecutor
        self._transcribe = transcribe
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr")
        self._lock = threading.Lock()
        self._future = None

    def submit(self, audio: np.ndarray):
        with self._lock:
            self._future = self._pool.submit(self._transcribe, audio)
            return self._future

    @property
    def busy(self) -> bool:
        return self._future is not None and not self._future.done()

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
