"""Speak a conversational reply while the LLM is still writing it."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from alfred.llm.base import GenerationCancelled
from alfred.speech import ReasoningFilter, ReplyStream, SpeechSegmenter


@dataclass
class StreamOutcome:
    text: str = ""
    spoken: bool = False
    cancelled: bool = False
    verdict: str = "reply"
    stats: dict | None = None


def _looks_structured(text: str) -> bool:
    return text.lstrip().startswith(("{", "[{", "```"))


def stream_reply(open_stream: Callable, messages, event_out, *, turn, language: str,
                 judge: Callable[[str], str] | None = None) -> StreamOutcome:
    """Generate one reply and publish it segment by segment.

    ``judge`` sees the draft before its first words are spoken and may return
    something other than ``"reply"``. Generation then stops silently, so an
    unverified guess is never read aloud. Text that looks like JSON or code is
    held back and returned unspoken.
    """
    reply = ReplyStream(turn.cancel if turn else None, language, started_at=turn.started_at if turn else None)
    reasoning, segmenter = ReasoningFilter(), SpeechSegmenter()
    outcome = StreamOutcome()
    raw: list[str] = []
    started_at = time.perf_counter()

    def publish(segments: list[str]) -> bool:
        for segment in segments:
            if not outcome.spoken:
                if judge is not None:
                    judged_at = time.perf_counter()
                    outcome.verdict = judge("".join(raw).strip())
                    print(f"[PERF] Draft ready after {judged_at - started_at:.3f}s, "
                          f"checked in {time.perf_counter() - judged_at:.3f}s")
                    if outcome.verdict != "reply":
                        return False
                if reply.cancelled:
                    raise GenerationCancelled()
                outcome.spoken = True
                event_out.put(reply)
                print(f"[PERF] First speech segment after {time.perf_counter() - started_at:.3f}s")
            if not reply.push(segment):
                raise GenerationCancelled()
        return True

    chunks = open_stream(messages, cancel=reply.cancel_event)
    try:
        for chunk in chunks:
            if chunk.stats:
                outcome.stats = chunk.stats
            visible = reasoning.feed(chunk.text)
            if not visible:
                continue
            raw.append(visible)
            if not outcome.spoken and _looks_structured("".join(raw)):
                continue
            segments = segmenter.feed(visible)
            if segments and not publish(segments):
                return outcome
        rest = reasoning.flush()
        raw.append(rest)
        if not _looks_structured("".join(raw)):
            if not publish([*segmenter.feed(rest), *segmenter.flush()]):
                return outcome
    except GenerationCancelled:
        outcome.cancelled = True
    except Exception as exc:
        if not outcome.spoken:
            raise
        print(f"[LLM] Reply stopped early: {exc}")
    finally:
        close = getattr(chunks, "close", None)
        if callable(close):
            close()
        reply.finish()
        outcome.text = reply.text if outcome.cancelled else "".join(raw).strip()
    return outcome
