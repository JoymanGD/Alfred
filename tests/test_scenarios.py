import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from alfred.scenarios import create_scenario, run_scenario, scan_scenarios


class RecordingDecider:
    def __init__(self, answer):
        self.answer = answer
        self.subject = None
        self.question = None

    def choose(self, subject, question, criteria, **kwargs):
        self.subject = subject
        self.question = question
        if self.answer not in criteria:
            raise AssertionError(f"Missing choice {self.answer}")
        return self.answer


class ScenarioTests(unittest.TestCase):
    def test_create_scenario_writes_new_text_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = create_scenario(
                "Morning routine",
                [{"action": "set_volume", "args": {"percent": 25}}],
                directory,
            )
            self.assertEqual(path.suffix, ".txt")
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["name"], "Morning routine")
            with self.assertRaises(FileExistsError):
                create_scenario("Morning routine", [{"action": "current_time", "args": {}}], directory)

    def test_run_scenario_uses_conversation_context_and_keeps_order(self):
        with tempfile.TemporaryDirectory() as directory:
            create_scenario("Quiet work", [
                {"action": "set_volume", "args": {"percent": 10}},
                {"action": "open_target", "args": {"target": "notepad"}},
            ], directory)
            create_scenario("Music break", [
                {"action": "play_music", "args": {"query": "jazz"}},
            ], directory)
            decider = RecordingDecider("scenario_1")
            context = SimpleNamespace(
                user_text="Do what makes sense now",
                recent_history=[
                    {"role": "user", "content": "I need to focus without distractions."},
                    {"role": "assistant", "content": "Understood."},
                ],
                decider=decider,
            )
            calls = []
            results = run_scenario(
                context,
                lambda action, args: calls.append((action, args)) or f"done-{action}",
                directory,
            )
            self.assertEqual([item[0] for item in calls], ["set_volume", "open_target"])
            self.assertEqual([item["result"] for item in results], ["done-set_volume", "done-open_target"])
            self.assertEqual(decider.subject["recent_conversation"], context.recent_history)
            self.assertIn("do not match keywords", decider.question)

    def test_invalid_scenario_files_are_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "broken.txt").write_text("not json", encoding="utf-8")
            self.assertEqual(scan_scenarios(directory), [])


if __name__ == "__main__":
    unittest.main()
