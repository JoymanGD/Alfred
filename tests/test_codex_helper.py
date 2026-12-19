"""Runs the helper with a stand-in for Codex CLI: a small script that reads the task and writes a result."""

import json
import os
import queue
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from alfred.codex_helper import CodexHelper, build_prompt

FAKE_CODEX = '''
import json, sys, time
from pathlib import Path
arguments = sys.argv[1:]
task = sys.stdin.buffer.read().decode("utf-8")
Path("seen.json").write_text(json.dumps({"arguments": arguments, "task": task}), encoding="utf-8")
if "sleep" in task:
    time.sleep(30)
result = {"done": "fail" not in task, "summary": "Готово,\\n  проверил.", "skill": {"script": "a.py"} if "repeatable" in task else None}
if "silent" not in task:
    Path(arguments[arguments.index("--output-last-message") + 1]).write_text(json.dumps(result), encoding="utf-8")
'''


@unittest.skipUnless(os.name == "nt", "Alfred runs on Windows")
class CodexHelperTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        (root / "fake.py").write_text(FAKE_CODEX, encoding="utf-8")
        launcher = root / "codex.cmd"
        launcher.write_text(f'@"{sys.executable}" "{root / "fake.py"}" %*\n', encoding="utf-8")
        self.workspace = root / "note book"
        self.helper = CodexHelper(self.workspace, r"C:\Alfred", lambda: str(launcher))
        self.outcomes = queue.Queue()
        # No console windows while the tests run.
        hidden = patch.object(subprocess, "CREATE_NEW_CONSOLE", subprocess.CREATE_NO_WINDOW)
        hidden.start()
        self.addCleanup(hidden.stop)

    def run_task(self, task):
        self.helper.start(task, "ru", self.outcomes.put)
        return self.outcomes.get(timeout=20)

    def test_task_arrives_unchanged_and_the_result_is_reported(self):
        task = 'Сделай "гифку" из C:\\видео & 100%PATH%.mp4 | del x'
        outcome = self.run_task(task)
        self.assertTrue(outcome.done)
        self.assertEqual(outcome.summary, "Готово, проверил.")
        self.assertIsNone(outcome.skill)
        self.assertEqual(self.run_task("repeatable").skill, {"script": "a.py"})
        self.run_task(task)
        seen = json.loads((self.workspace / "seen.json").read_text(encoding="utf-8"))
        self.assertIn(task, seen["task"])
        self.assertNotIn("гифку", " ".join(seen["arguments"]))
        self.assertIn("--approve-for-me", seen["arguments"])
        self.assertFalse([item for item in seen["arguments"] if "bypass" in item or "danger" in item])
        self.assertEqual(self.helper.status(), {"running": False})

    def test_codex_stops_after_the_first_proof(self):
        prompt = build_prompt("Открой проект в Unity", "ru", "C:\\Alfred")
        for part in ("answer at once", "do not see the user's windows", "closed by the user", "already open"):
            self.assertIn(part, prompt)

    def test_failure_and_missing_result_are_not_success(self):
        self.assertFalse(self.run_task("fail").done)
        silent = self.run_task("silent")
        self.assertFalse(silent.done)
        self.assertIn("не объяснил", silent.summary)

    def test_second_task_waits_and_stop_ends_the_first_silently(self):
        self.helper.start("sleep", "ru", self.outcomes.put)
        with self.assertRaisesRegex(RuntimeError, "still working"):
            self.helper.start("another", "ru", self.outcomes.put)
        self.assertTrue(self.helper.status()["running"])
        self.assertTrue(self.helper.stop())
        deadline = time.monotonic() + 10
        while self.helper.status()["running"] and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(self.helper.status()["running"])
        self.assertTrue(self.outcomes.empty())
        self.assertFalse(self.helper.stop())

    def test_missing_codex_is_an_error(self):
        helper = CodexHelper(self.workspace, "", lambda: None)
        self.assertFalse(helper.available())
        with self.assertRaisesRegex(RuntimeError, "not found"):
            helper.start("task", "ru", self.outcomes.put)


if __name__ == "__main__":
    unittest.main()
