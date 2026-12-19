"""Ollama backend, kept as the reliable fallback."""

from __future__ import annotations

from typing import Callable

from alfred.llm.base import LLMUnavailable, StreamChunk, cancellable, collect_stream

_STAT_KEYS = ("total_duration", "load_duration", "prompt_eval_count", "prompt_eval_duration",
              "eval_count", "eval_duration")


class OllamaBackend:
    name = "ollama"

    def __init__(self, model: str, *, options: dict | None = None,
                 ensure_running: Callable[[], None] | None = None, client=None):
        self.model = model
        self.options = dict(options or {})
        self._ensure_running = ensure_running
        self._client = client

    @property
    def client(self):
        if self._client is None:
            import ollama
            self._client = ollama
        return self._client

    def start(self) -> None:
        if self._ensure_running is not None:
            self._ensure_running()
        try:
            self.client.generate(model=self.model, prompt="", keep_alive=-1, options=self.options or None)
        except Exception as exc:
            raise LLMUnavailable(f"Ollama could not load {self.model}: {exc}") from exc

    def _kwargs(self, messages, think, json_mode, max_tokens) -> dict:
        kwargs = {"model": self.model, "messages": messages, "keep_alive": -1}
        options = dict(self.options)
        if think is not None:
            kwargs["think"] = think
        if json_mode:
            kwargs["format"] = "json"
            options.update(temperature=0, seed=42)
        if max_tokens:
            options["num_predict"] = max_tokens
        if options:
            kwargs["options"] = options
        return kwargs

    def chat(self, messages, *, think=None, json_mode=False, max_tokens=None, cancel=None) -> dict:
        kwargs = self._kwargs(messages, think, json_mode, max_tokens)
        if cancel is not None:
            return collect_stream(self._stream(kwargs, cancel))
        try:
            return self.client.chat(**kwargs)
        except ConnectionError as exc:
            raise LLMUnavailable(f"Ollama is not reachable: {exc}") from exc

    def stream(self, messages, *, think=None, cancel=None):
        return self._stream(self._kwargs(messages, think, False, None), cancel)

    def _stream(self, kwargs: dict, cancel):
        try:
            for part in cancellable(lambda: self.client.chat(**kwargs, stream=True), cancel):
                message = part.get("message") or {}
                stats = {key: part.get(key) for key in _STAT_KEYS} if part.get("done") else None
                yield StreamChunk(message.get("content") or "", message.get("thinking") or "", stats)
        except ConnectionError as exc:
            raise LLMUnavailable(f"Ollama is not reachable: {exc}") from exc

    def release(self) -> None:
        """Free the GPU memory while another model needs it."""
        self.client.generate(model=self.model, prompt="", keep_alive=0)

    def restore(self) -> None:
        self.start()

    def close(self) -> None:
        pass
