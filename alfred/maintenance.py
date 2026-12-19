"""Memory upkeep that runs between requests instead of delaying replies."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable

from alfred.llm.base import GenerationCancelled


class MemoryMaintenance:
    """Extracts long-term facts, refines skills and compacts the conversation while Alfred is idle.

    A new request cancels the running job, which is tried again later. After
    ``max_preemptions`` a job runs to completion, so steady talk cannot starve it.
    """

    def __init__(self, conversation_memory, long_term_memory, chat, normalize_text,
                 is_speaking: Callable[[], bool] = lambda: False, quiet_seconds: float = 1.5,
                 max_preemptions: int = 3, skills=None, skill_chat=None, hearing=None):
        self.conversation_memory = conversation_memory
        self.long_term_memory = long_term_memory
        self.chat = chat
        self.normalize_text = normalize_text
        self.is_speaking = is_speaking
        self.quiet_seconds = quiet_seconds
        self.max_preemptions = max_preemptions
        self.skills = skills
        self.skill_chat = skill_chat or chat
        self.hearing = hearing
        self._postponable = False
        self._messages: deque[tuple[str, dict]] = deque()
        self._condition = threading.Condition()
        self._busy = False
        self._stopped = False
        self._compaction_due = conversation_memory.has_unfinished()
        self._running = False
        self._last_activity = 0.0
        self._cancel = threading.Event()
        self._preemptions = 0

    def start(self) -> "MemoryMaintenance":
        threading.Thread(target=self._loop, name="memory-maintenance", daemon=True).start()
        return self

    def request_started(self) -> None:
        with self._condition:
            self._busy = True
        self.preempt()

    def request_finished(self, user_text: str = "") -> None:
        exchange = self.conversation_memory.last_exchange() if user_text else {}
        with self._condition:
            self._busy = False
            self._last_activity = time.monotonic()
            if user_text:
                self._messages.append((user_text, exchange))
                self._compaction_due = True
            self._condition.notify_all()

    def preempt(self) -> None:
        """Free the LLM now, for example as soon as the user starts to speak."""
        with self._condition:
            self._last_activity = time.monotonic()
            # Refining a skill or reviewing what was heard can always wait.
            if self._running and (self._postponable or self._preemptions < self.max_preemptions):
                self._cancel.set()

    def drain(self, timeout: float) -> None:
        """Give pending facts a last chance to be stored before shutdown."""
        deadline = time.monotonic() + timeout
        with self._condition:
            self._busy = False
            self._last_activity = 0.0
            self._condition.notify_all()
            while (self._messages or self._running) and time.monotonic() < deadline:
                self._condition.wait(0.1)
            self._stopped = True
            self._cancel.set()

    def _ready(self) -> bool:
        return (not self._busy and (self._messages or self._compaction_due or self._hearing_due() or self._skill_due())
                and not self.is_speaking()
                and time.monotonic() - self._last_activity >= self.quiet_seconds)

    def _skill_due(self) -> bool:
        return self.skills is not None and self.skills.has_work()

    def _hearing_due(self) -> bool:
        return self.hearing is not None and self.hearing.has_work()

    def _loop(self) -> None:
        while True:
            with self._condition:
                while not self._stopped and not self._ready():
                    self._condition.wait(0.2)
                if self._stopped:
                    return
                message = self._messages[0] if self._messages else None
                hearing_due = message is None and self._hearing_due()
                skill_due = message is None and not hearing_due and self._skill_due()
                self._cancel.clear()
                self._postponable = hearing_due or skill_due
                self._running = True
            finished = False
            try:
                self._run(message, skill_due, hearing_due)
                finished = True
            except GenerationCancelled:
                pass
            except Exception as exc:
                print(f"[MEMORY] Background upkeep failed: {exc}")
                finished = True
            with self._condition:
                self._running = False
                if finished:
                    self._preemptions = 0
                    if message is not None:
                        self._messages.popleft()
                    elif not (skill_due or hearing_due):
                        self._compaction_due = False
                else:
                    self._preemptions += 1
                self._condition.notify_all()

    def _run(self, message: tuple[str, dict] | None, skill_due: bool = False, hearing_due: bool = False) -> None:
        def chat(messages):
            return self.chat(messages, cancel=self._cancel)

        if hearing_due:
            self.hearing.review(chat, self.conversation_memory.last_exchange(12, 10),
                                self.long_term_memory.context() if self.long_term_memory is not None else "")
        elif skill_due:
            self.skills.generalize_next(lambda messages: self.skill_chat(messages, cancel=self._cancel))
        elif message is None:
            self.conversation_memory.compact_pending(chat)
        elif self.long_term_memory is not None:
            self.long_term_memory.learn(message[0], chat, self.normalize_text, exchange=message[1])
