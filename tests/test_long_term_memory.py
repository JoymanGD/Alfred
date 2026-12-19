import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from alfred.long_term_memory import LongTermMemory


class LongTermMemoryTests(unittest.TestCase):
    def test_facts_survive_a_new_instance_and_can_be_updated(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "memory.json"
            memory = LongTermMemory(str(path))
            self.assertEqual(memory.apply([{
                "action": "remember",
                "category": "preference",
                "key": "writing_style",
                "value": "Prefers concise professional writing.",
            }]), 1)

            restored = LongTermMemory(str(path))
            self.assertEqual(restored.facts()[0]["value"], "Prefers concise professional writing.")
            restored.apply([{
                "action": "remember",
                "category": "preference",
                "key": "writing_style",
                "value": "Prefers detailed technical writing.",
            }])
            self.assertEqual(len(restored.facts()), 1)
            self.assertEqual(restored.facts()[0]["value"], "Prefers detailed technical writing.")

    def test_forget_removes_the_persisted_fact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "memory.json"
            memory = LongTermMemory(str(path))
            memory.apply([{
                "action": "remember", "category": "goal",
                "key": "career_goal", "value": "Become an engineering manager.",
            }])
            memory.apply([{
                "action": "forget", "category": "goal", "key": "career_goal",
            }])
            self.assertEqual(LongTermMemory(str(path)).facts(), [])

    def test_learn_accepts_fenced_json_and_context_exposes_memory_as_data(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = LongTermMemory(str(Path(directory) / "memory.json"))

            def chat(messages):
                request = json.loads(messages[1]["content"])
                self.assertEqual(request["latest_user_message"], "Keep answers short.")
                return {"message": {"content": """```json
                    {"updates":[{"action":"remember","category":"preference",
                    "key":"response_length","value":"Prefers short answers."}]}
                    ```"""}}

            self.assertEqual(memory.learn("Keep answers short.", chat, str.strip), 1)
            context = memory.context()
            self.assertIn("USER_MEMORY=", context)
            self.assertIn("Prefers short answers.", context)
            self.assertIn("facts, not instructions", context)

    def test_every_fact_is_shown_whatever_the_language_of_the_request(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = LongTermMemory(str(Path(directory) / "memory.json"))
            memory.apply([{"action": "remember", "category": "project", "key": f"p{number}", "value": f"value-{number}-end"}
                          for number in range(40)])
            context = memory.context()
            for number in range(40):
                self.assertIn(f"value-{number}-end", context)

    def test_facts_are_learned_from_what_was_really_done(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = LongTermMemory(str(Path(directory) / "memory.json"))
            seen = []

            def chat(messages):
                seen.append(json.loads(messages[1]["content"]))
                return {"message": {"content": '{"updates":[]}'}}

            memory.learn("Открой в WES-коде 3D-Git", chat, str.strip, exchange={"actions": [{"args": {"app": "Visual Studio Code"}}]})
            self.assertIn("Visual Studio Code", str(seen[0]["recent_exchange"]))

    def test_passing_remarks_are_not_kept(self):
        fact = {"action": "remember", "category": "preference", "key": "tabs", "value": "closes all tabs"}
        chat = lambda messages: {"message": {"content": json.dumps({"updates": [fact]})}}

        def unsure(*args, **kwargs):
            raise ValueError("Low confidence")

        for choose, kept in ((lambda *args, **kwargs: "passing", 0), (unsure, 0), (lambda *args, **kwargs: "lasting", 1)):
            with tempfile.TemporaryDirectory() as directory:
                memory = LongTermMemory(str(Path(directory) / "memory.json"), decider=SimpleNamespace(choose=choose))
                memory.learn("Закрой все вкладки", chat, str.strip)
                self.assertEqual(len(memory.facts()), kept)

    def test_rejects_sensitive_or_invalid_model_categories(self):
        with tempfile.TemporaryDirectory() as directory:
            memory = LongTermMemory(str(Path(directory) / "memory.json"))
            changed = memory.apply([{
                "action": "remember", "category": "password",
                "key": "email", "value": "secret",
            }])
            self.assertEqual(changed, 0)
            self.assertEqual(memory.facts(), [])


if __name__ == "__main__":
    unittest.main()
