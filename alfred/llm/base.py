"""Shared contract of the LLM backends.

Every backend returns responses in the shape Alfred's tools already use:
``{"message": {"content": ..., "thinking": ...}, "eval_count": ..., ...}`` with
durations in nanoseconds, as Ollama reports them.
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Protocol

Message = dict[str, Any]


class GenerationCancelled(Exception):
    """The caller abandoned this generation."""


class LLMUnavailable(RuntimeError):
    """The backend itself is down, so another backend may serve the request."""


@dataclass(frozen=True)
class StreamChunk:
    text: str = ""
    reasoning: str = ""
    stats: dict | None = None


class LLMBackend(Protocol):
    name: str
    model: str

    def start(self) -> None: ...

    def chat(self, messages: list[Message], *, think: bool | None = None, json_mode: bool = False,
             max_tokens: int | None = None, cancel: threading.Event | None = None) -> dict: ...

    def stream(self, messages: list[Message], *, think: bool | None = None,
               cancel: threading.Event | None = None) -> Iterator[StreamChunk]: ...

    def release(self) -> None: ...

    def restore(self) -> None: ...

    def close(self) -> None: ...


class ChatFunction:
    """Callable used by the tools; ``structured`` and ``stream`` are its variants."""

    def __init__(self, backend: LLMBackend, think: bool | None = None, stream_think: bool | None = False):
        self.backend = backend
        self.think = think
        self.stream_think = stream_think

    def __call__(self, messages, cancel: threading.Event | None = None) -> dict:
        return self.backend.chat(messages, think=self.think, cancel=cancel)

    def structured(self, messages) -> dict:
        return self.backend.chat(messages, think=False, json_mode=True)

    def stream(self, messages, cancel: threading.Event | None = None) -> Iterator[StreamChunk]:
        return self.backend.stream(messages, think=self.stream_think, cancel=cancel)


def collect_stream(chunks: Iterable[StreamChunk]) -> dict:
    text, reasoning, stats = [], [], {}
    for chunk in chunks:
        text.append(chunk.text)
        reasoning.append(chunk.reasoning)
        if chunk.stats:
            stats = chunk.stats
    return {"message": {"role": "assistant", "content": "".join(text), "thinking": "".join(reasoning)}, **stats}


def cancellable(open_stream: Callable[[], Iterable], cancel: threading.Event | None,
                abort: Callable[[], None] | None = None, max_buffered: int = 64) -> Iterator:
    """Iterate a blocking stream while still reacting to ``cancel`` within about 50 ms.

    The stream is read on its own thread through a bounded queue. Leaving the
    iterator early, by cancellation or by the consumer, calls ``abort`` so the
    server stops generating.
    """
    buffered: queue.Queue = queue.Queue(maxsize=max_buffered)
    stopped = threading.Event()

    def put(item) -> bool:
        while not stopped.is_set():
            try:
                buffered.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def read() -> None:
        source = None
        try:
            source = open_stream()
            for item in source:
                if not put(("item", item)):
                    break
            put(("end", None))
        except BaseException as exc:  # forwarded to the consumer thread
            put(("error", exc))
        finally:
            close = getattr(source, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass

    threading.Thread(target=read, name="llm-stream", daemon=True).start()
    finished = False
    try:
        while True:
            if cancel is not None and cancel.is_set():
                raise GenerationCancelled()
            try:
                kind, value = buffered.get(timeout=0.05)
            except queue.Empty:
                continue
            if kind == "item":
                yield value
                continue
            finished = True
            if kind == "error":
                raise value
            return
    finally:
        stopped.set()
        if not finished and abort is not None:
            abort()
