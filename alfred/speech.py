"""Turn a growing LLM reply into ordered, speakable segments."""

from __future__ import annotations

import re
import threading
from typing import Iterator

_SENTENCE_END = re.compile(r"[.!?…]+[\"'»”)\]]*(?=\s)|\n+")
_CLAUSE_END = re.compile(r"[,;:—–](?=\s)")
# A period after these does not end a sentence. Single letters (initials, "т. е.") are handled separately.
_ABBREVIATIONS = {
    "гг", "ул", "им", "руб", "тыс", "млн", "млрд", "стр", "рис", "см", "др", "пр", "напр", "тел", "мин", "сек",
    "mr", "mrs", "ms", "dr", "prof", "st", "vs", "etc", "eg", "ie", "no", "fig", "approx",
}


class SpeechSegmenter:
    """Splits text at sentence ends, and at clause ends when a sentence runs long.

    The first segment is short so speech starts early. Later segments are longer,
    because there is audio playing meanwhile and longer text sounds more natural.
    """

    def __init__(self, first_min: int = 12, first_clause: int = 40, min_chars: int = 45,
                 clause_after: int = 130, max_chars: int = 260):
        self.first_min = first_min
        self.first_clause = first_clause
        self.min_chars = min_chars
        self.clause_after = clause_after
        self.max_chars = max_chars
        self._buffer = ""
        self._emitted = 0

    def feed(self, text: str) -> list[str]:
        self._buffer += text
        segments = []
        while (cut := self._find_cut()) is not None:
            segment, self._buffer = self._buffer[:cut], self._buffer[cut:]
            self._append(segments, segment)
        return segments

    def flush(self) -> list[str]:
        segments: list[str] = []
        segment, self._buffer = self._buffer, ""
        self._append(segments, segment)
        return segments

    def _append(self, segments: list[str], segment: str) -> None:
        segment = re.sub(r"\s+", " ", segment).strip()
        if segment:
            segments.append(segment)
            self._emitted += 1

    def _find_cut(self) -> int | None:
        text = self._buffer
        first = self._emitted == 0
        minimum = self.first_min if first else self.min_chars
        for match in _SENTENCE_END.finditer(text):
            if len(text[:match.end()].strip()) >= minimum and not self._is_abbreviation(text, match):
                return match.end()
        length = len(text.strip())
        if first and length >= self.first_clause:
            early = next((m.end() for m in _CLAUSE_END.finditer(text) if len(text[:m.end()].strip()) >= 24), None)
            if early is not None:
                return early
        elif length >= self.clause_after:
            clauses = [m.end() for m in _CLAUSE_END.finditer(text) if self.min_chars <= m.end() <= self.max_chars]
            if clauses:
                return clauses[-1]
        if length > self.max_chars:
            space = text.rfind(" ", self.min_chars, self.max_chars)
            return space + 1 if space > 0 else self.max_chars
        return None

    @staticmethod
    def _is_abbreviation(text: str, match: re.Match) -> bool:
        if match.group().strip("\"'»”)]") != ".":
            return False
        word = re.search(r"([^\W_]+)$", text[:match.start()])
        if word is None:
            return False
        token = word.group(1).casefold()
        if token.isdigit():
            # "1." opens a list item, while "... is 20." ends a sentence.
            return re.search(r"(?:^|[.!?…:\n])\s*$", text[:word.start()]) is not None
        return len(token) == 1 or token in _ABBREVIATIONS


class ReasoningFilter:
    """Drops reasoning blocks that a model leaks into its visible text, across chunk borders."""

    PAIRS = (("<think>", "</think>"), ("<|channel>", "<channel|>"))

    def __init__(self):
        self._pending = ""
        self._closing: str | None = None

    def feed(self, text: str) -> str:
        self._pending += text
        visible = []
        while self._pending:
            if self._closing is not None:
                end = self._pending.find(self._closing)
                if end < 0:
                    self._pending = self._pending[-(len(self._closing) - 1):]
                    break
                self._pending = self._pending[end + len(self._closing):]
                self._closing = None
                continue
            opened = min(((index, pair) for pair in self.PAIRS if (index := self._pending.find(pair[0])) >= 0),
                         default=None)
            if opened is not None:
                index, (opening, self._closing) = opened
                visible.append(self._pending[:index])
                self._pending = self._pending[index + len(opening):]
                continue
            held = self._partial_tag_length()
            cut = len(self._pending) - held
            visible.append(self._pending[:cut])
            self._pending = self._pending[cut:]
            break
        return "".join(visible)

    def flush(self) -> str:
        rest, self._pending = self._pending, ""
        return "" if self._closing is not None else rest

    def _partial_tag_length(self) -> int:
        return max((size for opening, _ in self.PAIRS for size in range(1, len(opening))
                    if self._pending.endswith(opening[:size])), default=0)


class ReplyStream:
    """One assistant reply, produced by the agent while the speaker consumes it.

    ``push`` blocks once the producer is ``max_ahead`` segments in front of speech,
    which in turn pauses reading from the LLM.
    """

    def __init__(self, cancel: threading.Event | None = None, language: str | None = None,
                 max_ahead: int | None = 32, started_at: float | None = None):
        self.cancel_event = cancel or threading.Event()
        self.language = language
        self.started_at = started_at
        self._max_ahead = max_ahead
        self._segments: list[str] = []
        self._consumed = 0
        self._finished = False
        self._condition = threading.Condition()

    @classmethod
    def from_text(cls, text: str) -> "ReplyStream":
        stream = cls(max_ahead=None)
        segmenter = SpeechSegmenter()
        for segment in [*segmenter.feed(text), *segmenter.flush()]:
            stream.push(segment)
        stream.finish()
        return stream

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    @property
    def text(self) -> str:
        with self._condition:
            return " ".join(self._segments)

    def push(self, segment: str) -> bool:
        with self._condition:
            while (self._max_ahead is not None and not self.cancelled
                   and len(self._segments) - self._consumed >= self._max_ahead):
                self._condition.wait(0.05)
            if self.cancelled or self._finished:
                return False
            self._segments.append(segment)
            self._condition.notify_all()
            return True

    def finish(self) -> None:
        with self._condition:
            self._finished = True
            self._condition.notify_all()

    def cancel(self) -> None:
        self.cancel_event.set()
        with self._condition:
            self._condition.notify_all()

    def segments(self, *, consume: bool = False) -> Iterator[str]:
        """Yield segments in order as they arrive. Only the speech reader sets ``consume``."""
        index = 0
        while True:
            with self._condition:
                while index >= len(self._segments) and not self._finished and not self.cancelled:
                    self._condition.wait(0.05)
                if index >= len(self._segments) or (consume and self.cancelled):
                    return
                segment = self._segments[index]
                index += 1
                if consume:
                    self._consumed = index
                    self._condition.notify_all()
            yield segment
