"""Hands a task that Alfred cannot do himself to Codex CLI and reports the outcome.

``alfred/tools/codex.py`` changes Alfred's own code. This helper works on the user's
other tasks, in its own folder and with Codex's sandbox switched on.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

TIMEOUT_SECONDS = 900
RESULT_SCHEMA = {
    "type": "object",
    "properties": {
        "done": {"type": "boolean", "description": "true only if the whole task is completed and checked"},
        "summary": {"type": "string", "description": "one or two short spoken sentences without markdown"},
        "skill": {
            "description": "the script that repeats this kind of task, or null if no script can do it",
            "anyOf": [{"type": "null"}, {
                "type": "object",
                "properties": {
                    "script": {"type": "string", "description": "file name of the Python script in the current folder"},
                    "title": {"type": "string", "description": "short name of the skill"},
                    "goal": {"type": "string", "description": "what the script achieves, in general words"},
                    "parameters": {"type": "array", "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "description": "lower case English identifier"},
                            "description": {"type": "string"},
                            "example": {"type": "string", "description": "the value used for this task"},
                        },
                        "required": ["name", "description", "example"],
                        "additionalProperties": False,
                    }},
                },
                "required": ["script", "title", "goal", "parameters"],
                "additionalProperties": False,
            }],
        },
    },
    "required": ["done", "summary", "skill"],
    "additionalProperties": False,
}


@dataclass(frozen=True)
class CodexOutcome:
    done: bool
    summary: str
    skill: dict | None = None


def build_prompt(task: str, language: str, project_dir: str) -> str:
    return (
        "You help Alfred, a local voice assistant, with a task on the user's Windows computer that his own actions "
        "cannot do. The user approved exactly this task.\n\n"
        f"TASK: {task}\n\n"
        "The current folder is your notebook. If NOTES.md exists, look there first for a solution of a similar task.\n"
        "Complete the task and check the result. Do nothing beyond the task. Do not delete or overwrite the user's files "
        "unless the task says so, and do not install software: if something is missing, say what. "
        f"Do not change Alfred's project in {project_dir} outside this notebook.\n"
        "\nAlfred must be able to repeat this kind of task later without you, with other values. So solve it with a "
        "reusable Python script in this folder, and do this task by running that script:\n"
        f"- It is started as: \"{sys.executable}\" -I script.py input.json. The JSON file holds one object with the "
        "parameters, all of them strings. No other arguments, no questions to the user, no window that waits.\n"
        "- Parameters are only the things that the user would say differently next time, usually one to three: "
        "files, folders, names, numbers, texts. Everything else gets a sensible fixed value in the code or is found out "
        "by the script: waiting times, process names, technical options. Nothing depends on this folder.\n"
        "- The user speaks, so a file, folder or program may also be given by its spoken name. Look for it in the "
        "usual places, ignoring case, spaces and hyphens, and end with a clear message if nothing or more than one "
        "thing matches.\n"
        "- It uses the standard library, packages that this interpreter already has, and programs that are already "
        "installed. It never overwrites or deletes the user's files unless that is the purpose of the task.\n"
        "- It checks its own result, prints one short line about the outcome, and ends with a non-zero exit code and "
        "a clear message if something is wrong.\n"
        "- It ends as soon as the goal is visible and waits a minute or two at most. If a program that it started has "
        "closed again, it notices that and ends at once.\n"
        "- If the goal is already reached, for example because the program is already open with the right content, it says "
        "so and ends successfully without doing it twice.\n"
        "\nWhen the task is finished:\n"
        "- The check inside the script is the proof. Once it has succeeded for this task, you are finished: answer at "
        "once. Do not start the program again, do not look at it once more with other commands, and do not rebuild a "
        "script that works.\n"
        "- Commands in your sandbox do not see the user's windows: a program that is open in front of the user has an "
        "empty window title and no window handle there. That proves nothing. Only the script, run with the needed "
        "permission, can see windows.\n"
        "- The user sits at this computer and may close, move or use what you opened. A program that is gone later was "
        "most likely closed by the user. That is fine, and nothing has to be done about it.\n"
        "- The user is waiting. After about ten minutes finish with what works, or say what is missing. You are stopped "
        f"after {TIMEOUT_SECONDS // 60} minutes.\n\n"
        "Describe the script in the skill field of your answer, with the values of this task as examples, and in NOTES.md. "
        "Use null only if this kind of task needs your judgement each time.\n\n"
        f"Write summary, title, goal and parameter descriptions in {'Russian' if language == 'ru' else 'English'}. "
        "The summary will be read aloud: say what was done, or why it was not."
    )


class CodexHelper:
    """Runs one task at a time in its own console window."""

    def __init__(self, workspace: Path, project_dir: str, find_codex: Callable[[], str | None]):
        self.workspace = workspace
        self.project_dir = project_dir
        self.find_codex = find_codex
        self._lock = threading.Lock()
        self._process: subprocess.Popen | None = None
        self._task = ""
        self._started_at = 0.0
        self._stopped = False

    def available(self) -> bool:
        try:
            return bool(self.find_codex())
        except Exception:
            return False

    def command(self, codex: str, result: str, schema: str) -> list[str]:
        return [
            codex, "exec", "--cd", str(self.workspace), "--skip-git-repo-check", "--color", "never",
            # Commands run in a sandbox that can write to the notebook and the temporary folder. Codex reviews requests to go beyond it.
            "--approve-for-me",
            "--output-schema", schema, "--output-last-message", result, "-",
        ]

    def start(self, task: str, language: str, on_finished: Callable[[CodexOutcome], None]) -> None:
        codex = self.find_codex()
        if not codex:
            raise RuntimeError("Codex CLI was not found")
        with self._lock:
            if self._process is not None:
                raise RuntimeError("Codex is still working on another task")
            self.workspace.mkdir(parents=True, exist_ok=True)
            folder = tempfile.TemporaryDirectory(prefix="alfred_codex_", ignore_cleanup_errors=True)
            try:
                files = {name: os.path.join(folder.name, name) for name in ("prompt.txt", "schema.json", "result.json")}
                Path(files["prompt.txt"]).write_text(build_prompt(task, language, self.project_dir), encoding="utf-8")
                Path(files["schema.json"]).write_text(json.dumps(RESULT_SCHEMA), encoding="utf-8")
                # The task reaches Codex through a file, so its text is never part of a command line.
                script = os.path.join(folder.name, "run.bat")
                line = subprocess.list2cmdline(self.command(codex, files["result.json"], files["schema.json"]))
                Path(script).write_text(
                    f'@echo off\nchcp 65001 > nul\ntitle Codex helps Alfred\ncall {line} < "{files["prompt.txt"]}"\n',
                    encoding="utf-8")
                process = subprocess.Popen(
                    ["cmd", "/c", script], cwd=str(self.workspace),
                    creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
            except Exception:
                folder.cleanup()
                raise
            self._process, self._task, self._started_at, self._stopped = process, task, time.monotonic(), False
        print("[CODEX] Working on a delegated task.")
        threading.Thread(target=self._watch, args=(process, folder, files["result.json"], language, on_finished),
                         name="codex-helper", daemon=True).start()

    def _watch(self, process, folder, result_path: str, language: str, on_finished) -> None:
        russian = language == "ru"
        try:
            process.wait(timeout=TIMEOUT_SECONDS)
            outcome = self._read_outcome(result_path, process.returncode, russian)
        except subprocess.TimeoutExpired:
            self._kill(process)
            outcome = CodexOutcome(False, f"Codex не успел закончить за {TIMEOUT_SECONDS // 60} минут, я его остановил." if russian
                                   else f"Codex did not finish within {TIMEOUT_SECONDS // 60} minutes, so I stopped it.")
        except Exception as exc:
            outcome = CodexOutcome(False, f"Ошибка Codex: {exc}" if russian else f"Codex error: {exc}")
        finally:
            folder.cleanup()
        with self._lock:
            stopped, self._process = self._stopped, None
        print(f"[CODEX] Delegated task ended: done={outcome.done}, stopped={stopped}")
        if not stopped:
            on_finished(outcome)

    @staticmethod
    def _read_outcome(path: str, code: int, russian: bool) -> CodexOutcome:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            summary = " ".join(str(data["summary"]).split())[:600]
            if summary:
                skill = data.get("skill")
                return CodexOutcome(data["done"] is True and code == 0, summary, skill if isinstance(skill, dict) else None)
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return CodexOutcome(False, "Codex не справился с задачей и не объяснил почему." if russian
                            else "Codex could not complete the task and gave no reason.")

    def status(self) -> dict:
        with self._lock:
            if self._process is None:
                return {"running": False}
            return {"running": True, "task": self._task, "seconds": int(time.monotonic() - self._started_at)}

    def stop(self) -> bool:
        with self._lock:
            process = self._process
            if process is None:
                return False
            self._stopped = True
        self._kill(process)
        return True

    @staticmethod
    def _kill(process) -> None:
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=False)
