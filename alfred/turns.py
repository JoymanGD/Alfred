"""Conversation turns: one cancellation signal shared by generation, synthesis and playback."""

from __future__ import annotations

import itertools
import threading
import time


class Turn:
    """A single user request. Setting ``cancel`` abandons its spoken reply, never its actions."""

    _ids = itertools.count(1)

    def __init__(self, text: str = ""):
        self.id = next(self._ids)
        self.text = text
        self.next: Turn | None = None
        self.cancel = threading.Event()
        self.started_at = time.perf_counter()


class UserRequest(str):
    """Text placed on the agent queue together with the turn it belongs to.

    ``voice`` holds how a spoken request was heard. It is None for typed text.
    """

    turn: Turn | None
    voice: object | None

    def __new__(cls, text: str, turn: Turn | None = None, voice=None):
        request = super().__new__(cls, text)
        request.turn = turn
        request.voice = voice
        return request


class TurnManager:
    def __init__(self):
        self._lock = threading.Lock()
        self._current: Turn | None = None

    @property
    def current(self) -> Turn | None:
        with self._lock:
            return self._current

    def begin(self, text: str = "") -> Turn:
        """Start a new turn and abandon the spoken reply of the previous one."""
        turn = Turn(text)
        with self._lock:
            previous, self._current = self._current, turn
        if previous is not None:
            previous.next = turn
            previous.cancel.set()
        return turn

    def cancel_current(self) -> None:
        turn = self.current
        if turn is not None:
            turn.cancel.set()
