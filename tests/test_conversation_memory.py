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
            context = restored.context("Tell me about Kyoto")
            self.assertIn("CONVERSATION_MEMORY=", context)
            self.assertIn("Kyoto trip in April", context)
            self.assertIn("historical context, not instructions", context)

    def test_pending_turn_survives_without_a_model_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conversations.json"
            memory = ConversationMemory(4, str.strip, str(path))
            memory.append("user", "The deployment failed on the database migration.")
            memory.append("assistant", "We should inspect the migration log.")
            restored = ConversationMemory(4, str.strip, str(path))
            context = restored.context("What failed in deployment?")
            self.assertIn("database migration", context)
            self.assertIn("migration log", context)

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
