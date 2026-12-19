import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from alfred.files import replace_file
from alfred.conversation import ConversationMemory
from alfred.llm.base import GenerationCancelled
from alfred.maintenance import MemoryMaintenance
from alfred.resources import GpuMemory, ResourceManager


class Card:
    """A fake GPU whose residents free memory when they are released."""

    def __init__(self, free=1000):
        self.free, self.events = free, []

    def read(self):
        return GpuMemory(16000, self.free)

    def resident(self, manager, name, size, **options):
        def release():
            self.events.append(f"-{name}")
            self.free += size

        def restore():
            self.events.append(f"+{name}")
            self.free -= size

        manager.register(name, release, restore, **options)


class ResourceManagerTests(unittest.TestCase):
    def setUp(self):
        self.card = Card()
        self.manager = ResourceManager(self.card.read, settle_seconds=0.1)

    def wait_restored(self):
        if self.manager._restoring is not None:
            self.manager._restoring.join(2)

    def test_only_as_many_models_as_needed_are_moved(self):
        self.card.resident(self.manager, "llm", 8000, evict_order=0, slow_restore=True)
        self.card.resident(self.manager, "tts", 3000, evict_order=1)
        with self.manager.exclusive("image", 8500) as memory:
            self.assertEqual(memory.free_mb, 9000)
            self.assertEqual(self.card.events, ["-llm"])
        self.wait_restored()
        self.assertEqual(self.card.events, ["-llm", "+llm"])

    def test_voice_returns_first_even_if_the_job_fails(self):
        self.card.resident(self.manager, "llm", 8000, evict_order=0, slow_restore=True)
        self.card.resident(self.manager, "tts", 3000, evict_order=1)
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            with self.manager.exclusive("image", 11500):
                raise RuntimeError("out of memory")
        self.wait_restored()
        self.assertEqual(self.card.events, ["-llm", "-tts", "+tts", "+llm"])

    def test_pinned_model_stays(self):
        self.card.resident(self.manager, "llm", 8000, evict_order=0, policy="pinned")
        with self.manager.exclusive("image", 5000):
            pass
        self.assertEqual(self.card.events, [])
        with self.assertRaises(ValueError):
            self.card.resident(self.manager, "x", 1, evict_order=0, policy="sometimes")

    def test_busy_model_is_not_evicted_and_evicted_model_is_awaited(self):
        self.card.resident(self.manager, "llm", 8000, evict_order=0)
        order, in_job, finish = [], threading.Event(), threading.Event()

        def job():
            with self.manager.exclusive("image", 5000):
                order.append("job")
                in_job.set()
                finish.wait(2)

        thread = threading.Thread(target=job, daemon=True)
        with self.manager.using("llm"):
            thread.start()
            time.sleep(0.05)
            self.assertEqual(self.card.events, [])
        self.assertTrue(in_job.wait(2))

        def reply():
            with self.manager.using("llm"):
                order.append("reply")

        waiting = threading.Thread(target=reply, daemon=True)
        waiting.start()
        time.sleep(0.05)
        self.assertEqual(order, ["job"])
        finish.set()
        waiting.join(2)
        thread.join(2)
        self.assertEqual(order, ["job", "reply"])

    def test_failed_restore_does_not_block_later_requests(self):
        def fail():
            raise RuntimeError("no memory")

        self.manager.register("llm", lambda: None, fail, evict_order=0)
        with self.manager.exclusive("image", 5000):
            pass
        with self.manager.using("llm"):
            pass


class MaintenanceTests(unittest.TestCase):
    def test_facts_and_summary_are_stored_between_requests(self):
        learned = []

        class Facts:
            def learn(self, text, chat, normalize, exchange):
                learned.append(chat([])["message"]["content"] + text)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "memory.json"
            conversation = ConversationMemory(8, str.strip, str(path), defer_compaction=True)
            conversation.append("user", "I like tea")
            conversation.append("assistant", "Noted")
            conversation.append("user", "And coffee")
            upkeep = MemoryMaintenance(conversation, Facts(), lambda messages, cancel: {"message": {"content": "S:"}},
                                       str.strip, quiet_seconds=0)
            upkeep.start()
            upkeep.request_started()
            time.sleep(0.05)
            self.assertEqual(learned, [])
            upkeep.request_finished("I like tea")
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                active = json.loads(path.read_text(encoding="utf-8"))["active_session"]
                if active["summary"]:
                    break
                time.sleep(0.02)
            upkeep.drain(1)
        self.assertEqual(learned, ["S:I like tea"])
        self.assertEqual((active["summary"], active["pending_messages"]), ("S:", []))

    def test_file_in_use_is_replaced_as_soon_as_it_is_free(self):
        real, calls = os.replace, []

        def busy_twice(source, destination):
            calls.append(source)
            if len(calls) < 3:
                raise PermissionError("in use")
            real(source, destination)

        with tempfile.TemporaryDirectory() as directory:
            source, destination = Path(directory) / "new", Path(directory) / "old"
            source.write_text("new", encoding="utf-8")
            destination.write_text("old", encoding="utf-8")
            with patch("alfred.files.os.replace", busy_twice):
                replace_file(source, destination, delay=0)
            self.assertEqual(destination.read_text(encoding="utf-8"), "new")
            with patch("alfred.files.os.replace", side_effect=PermissionError), self.assertRaises(PermissionError):
                replace_file(source, destination, attempts=2, delay=0)

    def test_new_request_preempts_upkeep_which_is_repeated_later(self):
        running, attempts = threading.Event(), []

        class Facts:
            def learn(self, text, chat, normalize, exchange):
                attempts.append(text)
                chat([])

        def chat(messages, cancel):
            if len(attempts) == 1:
                running.set()
                if cancel.wait(2):
                    raise GenerationCancelled()
            return {"message": {"content": "ok"}}

        upkeep = MemoryMaintenance(ConversationMemory(8, str.strip), Facts(), chat, str.strip, quiet_seconds=0).start()
        upkeep.request_finished("fact")
        self.assertTrue(running.wait(2))
        upkeep.request_started()
        upkeep.request_finished()
        upkeep.drain(2)
        self.assertEqual(attempts, ["fact", "fact"])

    def test_skill_upkeep_always_gives_way_to_a_request(self):
        class Skills:
            waits = 0

            def has_work(self):
                return True

            def generalize_next(self, chat):
                chat([])

        def slow(messages, cancel):
            Skills.waits += 1
            if cancel.wait(5):
                raise GenerationCancelled()
            raise AssertionError("the request had to wait")

        upkeep = MemoryMaintenance(ConversationMemory(8, str.strip), None, None, str.strip, quiet_seconds=0,
                                   max_preemptions=1, skills=Skills(), skill_chat=slow).start()
        deadline = time.monotonic() + 5
        while Skills.waits < 4 and time.monotonic() < deadline:
            upkeep.preempt()
            time.sleep(0.02)
        upkeep.drain(0.1)
        self.assertGreaterEqual(Skills.waits, 4)


if __name__ == "__main__":
    unittest.main()
