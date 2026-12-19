import queue
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from alfred.tools.codex import CodexTool, CodexToolConfig


class CodexCompletionTests(unittest.TestCase):
    def test_completed_codex_job_reports_its_summary_and_restarts(self):
        with tempfile.TemporaryDirectory() as directory:
            output_file = Path(directory) / "result.txt"
            prompt_file = Path(directory) / "prompt.txt"
            script_file = Path(directory) / "runner.bat"
            output_file.write_text("**Added the requested feature.**", encoding="utf-8")
            prompt_file.write_text("prompt", encoding="utf-8")
            script_file.write_text("script", encoding="utf-8")
            process = SimpleNamespace(returncode=0, wait=lambda timeout: None)
            messages = queue.Queue()
            restarted = threading.Event()

            def control(action, **kwargs):
                self.assertEqual(action, "restart_assistant")
                restarted.set()

            tool = CodexTool(CodexToolConfig(codex_exe="codex", project_dir=directory))
            tool._watch_codex_process(
                process, str(output_file), str(prompt_file), str(script_file),
                messages, control, "en",
            )

            self.assertEqual(messages.get(timeout=3), "Added the requested feature")
            self.assertTrue(restarted.wait(timeout=3))


if __name__ == "__main__":
    unittest.main()
