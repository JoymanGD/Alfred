"""Backend selection with automatic fallback."""

from __future__ import annotations

import threading
from contextlib import nullcontext

from alfred.llm.base import LLMUnavailable


class FallbackBackend:
    """Use the preferred backend and switch to the next one when it becomes unavailable.

    Only one backend is loaded at a time.
    """

    def __init__(self, *backends, resources=None, resource_name: str = "llm",
                 on_ready=None):
        if not backends:
            raise ValueError("At least one LLM backend is required")
        self.backends = list(backends)
        self.resources = resources
        self.resource_name = resource_name
        self.on_ready = on_ready
        self._index = 0
        self._lock = threading.RLock()

    @property
    def active(self):
        return self.backends[self._index]

    @property
    def name(self) -> str:
        return self.active.name

    @property
    def model(self) -> str:
        return self.active.model

    def start(self) -> None:
        with self._lock:
            while True:
                try:
                    self.active.start()
                    print(f"[LLM] Backend ready: {self.name}, model={self.model}")
                    if self.on_ready is not None:
                        self.on_ready(self)
                    return
                except LLMUnavailable as exc:
                    if not self._advance(exc):
                        raise

    def _advance(self, reason: Exception) -> bool:
        if self._index + 1 >= len(self.backends):
            return False
        failed = self.active
        try:
            failed.close()
        except Exception as exc:
            print(f"[LLM] Could not close {failed.name}: {exc}")
        self._index += 1
        print(f"[LLM] {failed.name} is unavailable: {reason}. Switching to {self.name}.")
        return True

    def _fail_over(self, failed, reason: Exception) -> None:
        with self._lock:
            if self.active is not failed:
                return  # another request already switched
            if not self._advance(reason):
                raise reason
            self.start()

    def _using(self):
        return self.resources.using(self.resource_name) if self.resources is not None else nullcontext()

    def chat(self, messages, **kwargs) -> dict:
        while True:
            backend = self.active
            try:
                with self._using():
                    return backend.chat(messages, **kwargs)
            except LLMUnavailable as exc:
                self._fail_over(backend, exc)

    def stream(self, messages, **kwargs):
        while True:
            backend = self.active
            produced = False
            try:
                with self._using():
                    for chunk in backend.stream(messages, **kwargs):
                        produced = True
                        yield chunk
                return
            except LLMUnavailable as exc:
                if produced:
                    raise  # repeating the request would repeat words already spoken
                self._fail_over(backend, exc)

    def release(self) -> None:
        with self._lock:
            self.active.release()

    def restore(self) -> None:
        self.start()

    def close(self) -> None:
        with self._lock:
            self.active.close()


def create_llm_backend(config, ensure_ollama, resources=None, on_ready=None) -> FallbackBackend:
    from alfred.llm.llamacpp_backend import LlamaCppBackend, LlamaCppConfig
    from alfred.llm.ollama_backend import OllamaBackend

    if config.llm_backend not in {"auto", "llamacpp", "ollama"}:
        raise ValueError(f"ALFRED_LLM_BACKEND must be auto, llamacpp or ollama, not {config.llm_backend!r}")
    ollama_backend = OllamaBackend(
        config.ollama_model, ensure_running=ensure_ollama,
        options={"num_ctx": config.ollama_num_ctx} if config.ollama_num_ctx else None,
    )
    if config.llm_backend == "ollama":
        return FallbackBackend(ollama_backend, resources=resources, on_ready=on_ready)
    llama = LlamaCppBackend(LlamaCppConfig(
        server_exe=config.llamacpp_exe, model_path=config.llamacpp_model, mmproj_path=config.llamacpp_mmproj,
        draft_path=config.llamacpp_draft if config.mtp_enabled else "", alias=config.llamacpp_alias,
        port=config.llamacpp_port, ctx_size=config.llm_ctx, gpu_layers=config.llm_gpu_layers,
        flash_attention=config.llm_flash_attention, kv_cache_type=config.llm_kv_cache_type,
        draft_depth=config.mtp_draft_depth, log_path=config.llamacpp_log,
    ))
    return FallbackBackend(llama, ollama_backend, resources=resources, on_ready=on_ready)
