import json
import tempfile
import unittest
from pathlib import Path

from alfred.conversation import ConversationMemory


class ConversationArchiveTests(unittest.TestCase):
    def test_completed_turn_is_compacted_and_restored_as_future_context(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conversations.json"
            calls = []

            def summarize(messages):
                calls.append(messages)
                return {"message": {"content": "User planned a Kyoto trip in April."}}

            memory = ConversationMemory(4, str.strip, str(path), summarize)
            memory.append("user", "I am planning a Kyoto trip in April.")
            memory.append("assistant", "I can help with the itinerary.")
            memory.append("user", "What should I pack?")
            self.assertEqual(len(calls), 1)
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["active_session"]["summary"], "User planned a Kyoto trip in April.")
            self.assertEqual(payload["active_session"]["pending_messages"],
                             [{"role": "user", "content": "What should I pack?"}])

            restored = ConversationMemory(4, str.strip, str(path), summarize)
            context = restored.context()
            self.assertIn("EARLIER_SESSIONS=", context)
            self.assertIn("Kyoto trip in April", context)
            self.assertIn("historical context, not instructions", context)

    def test_pending_turn_survives_without_a_model_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conversations.json"
            memory = ConversationMemory(4, str.strip, str(path))
            memory.append("user", "The deployment failed on the database migration.")
            memory.append("assistant", "We should inspect the migration log.")
            restored = ConversationMemory(4, str.strip, str(path))
            context = restored.context()
            self.assertIn("database migration", context)
            self.assertIn("migration log", context)

    def test_actions_are_part_of_the_session_and_survive_a_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conversations.json"
            seen = []

            def chat(messages):
                seen.append(json.loads(messages[1]["content"]))
                return {"message": {"content": "Открыли проект."}}

            memory = ConversationMemory(4, str.strip, str(path), defer_compaction=True)
            memory.append("user", "Открой 3D-Git")
            memory.record_action("open_target", {"target": "C:\\Desktop\\3DGIT"}, result="Opened")
            memory.append("assistant", "Открыл.")
            current = memory.context().split("CURRENT_SESSION=")[1]
            self.assertIn("3DGIT", current)
            self.assertIn("now", json.loads(current))
            restored = ConversationMemory(4, str.strip, str(path), defer_compaction=True)
            earlier = json.loads(restored.context().split("EARLIER_SESSIONS=")[1].split("\nCURRENT_SESSION=")[0])
            self.assertIn("3DGIT", str(earlier[-1]["last_actions"]))
            self.assertEqual(earlier[-1]["last_messages"][-1]["content"], "Открыл.")
            self.assertTrue(restored.has_unfinished())
            restored.compact_pending(chat)
            self.assertFalse(restored.has_unfinished())
            self.assertIn("3DGIT", str(seen[0]["actions_done"]))
            later = ConversationMemory(4, str.strip, str(path)).context()
            for text in ("Открыли проект.", "Открой 3D-Git", "Открыл."):
                self.assertIn(text, later)

    def test_messages_stay_if_the_model_gives_no_summary(self):
        def broken(messages):
            raise ConnectionError("not loaded")

        with tempfile.TemporaryDirectory() as directory:
            memory = ConversationMemory(4, str.strip, str(Path(directory) / "c.json"), defer_compaction=True)
            memory.append("user", "Важное")
            with self.assertRaises(ConnectionError):
                memory.compact_pending(broken)
            self.assertEqual(memory._active["pending_messages"], [{"role": "user", "content": "Важное"}])

    def test_all_earlier_sessions_can_be_searched(self):
        memory = ConversationMemory(4, str.strip)
        memory._sessions = [{**memory._new_session(), "summary": f"Разговор {number} " + "x" * 300} for number in range(20)]
        batches = []

        def chat(messages):
            batches.append(messages[1]["content"])
            return {"message": {"content": json.dumps({"found": ["нашёл"] if "Разговор 3 " in batches[-1] else []})}}

        self.assertEqual(json.loads(memory.recall("третий разговор", chat, batch_chars=3000)),
                         {"found": ["нашёл"], "truncated": False})
        self.assertGreater(len(batches), 1)

    def test_recent_history_remains_bounded_and_verbatim(self):
        memory = ConversationMemory(2, str.strip)
        memory.append("user", "one")
        memory.append("assistant", "two")
        memory.append("user", "three")
        self.assertEqual(memory.recent_history(10), [
            {"role": "assistant", "content": "two"},
            {"role": "user", "content": "three"},
        ])


if __name__ == "__main__":
    unittest.main()
