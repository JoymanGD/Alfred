"""Scripts that Codex wrote while solving a task, kept so that Alfred can repeat it alone.

The file name contains the hash of the content, so a changed script is never run. Inputs
reach a script through a JSON file and are never part of a command line.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

MAX_SCRIPT_BYTES = 200_000
TIMEOUT_SECONDS = 900
_NAME = re.compile(r"script-([0-9a-f]{32})\.py")
_PARAMETER = re.compile(r"[a-z][a-z0-9_]*")


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()[:32]


class ScriptStore:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder)

    def add(self, source: Path, title: str, parameters: dict[str, dict]) -> str:
        """Keep a copy of a working script. Returns its name."""
        if source.stat().st_size > MAX_SCRIPT_BYTES:
            raise ValueError("The script is too large")
        content = source.read_bytes()
        try:
            ast.parse(content)
        except (SyntaxError, ValueError) as exc:
            raise ValueError(f"The script is not valid Python: {exc}") from exc
        name = f"script-{_digest(content)}.py"
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / name).write_bytes(content)
        (self.folder / name).with_suffix(".json").write_text(
            json.dumps({"title": title, "parameters": parameters}, ensure_ascii=False, indent=2), encoding="utf-8")
        return name

    def read(self, name: str) -> tuple[bytes, dict]:
        """The unchanged content of a script and its description."""
        match = _NAME.fullmatch(name)
        if match is None:
            raise ValueError("Unknown script; use list_skills first")
        try:
            content = (self.folder / name).read_bytes()
            info = json.loads((self.folder / name).with_suffix(".json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError("The learned script is missing") from exc
        if _digest(content) != match.group(1):
            raise ValueError("The learned script was changed, so it is not run")
        return content, info

    def check_inputs(self, name: str, inputs) -> tuple[dict[str, str], dict]:
        _, info = self.read(name)
        expected = set(info["parameters"])
        if not isinstance(inputs, dict) or set(inputs) != expected:
            raise ValueError(f"The script needs exactly these inputs: {sorted(expected)}")
        if any(isinstance(value, (dict, list)) or value is None or not str(value).strip() for value in inputs.values()):
            raise ValueError("Every input of the script needs a value")
        return {key: str(value).strip() for key, value in inputs.items()}, info

    def run(self, name: str, inputs: dict[str, str], check: Callable[[float], None] = lambda seconds: None) -> str:
        """Run a script to its end. ``check`` is called meanwhile and may raise to stop it."""
        content, _ = self.read(name)
        with tempfile.TemporaryDirectory(prefix="alfred_script_", ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            script, data, log = root / "script.py", root / "input.json", root / "output.txt"
            script.write_bytes(content)
            data.write_text(json.dumps(inputs, ensure_ascii=False), encoding="utf-8")
            with log.open("wb") as output:
                process = subprocess.Popen(
                    [sys.executable, "-I", "-X", "utf8", str(script), str(data)], cwd=folder,
                    stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                started_at = time.monotonic()
                try:
                    while process.poll() is None:
                        seconds = time.monotonic() - started_at
                        if seconds > TIMEOUT_SECONDS:
                            raise TimeoutError(f"The script did not finish within {TIMEOUT_SECONDS // 60} minutes")
                        check(seconds)
                        time.sleep(0.1)
                except BaseException:
                    _kill(process)
                    raise
            text = log.read_bytes().decode("utf-8", errors="replace").strip()[-2000:]
        if process.returncode:
            raise RuntimeError(f"The script failed: {text or f'exit code {process.returncode}'}")
        return text or "The script finished successfully"

    def keep_only(self, names: set[str]) -> None:
        if self.folder.is_dir():
            for path in self.folder.glob("script-*.py"):
                if path.name not in names:
                    path.unlink(missing_ok=True)
                    path.with_suffix(".json").unlink(missing_ok=True)


def checked_parameters(items) -> dict[str, dict]:
    parameters = {}
    if not isinstance(items, list) or len(items) > 10:
        raise ValueError("The script has no valid list of parameters")
    for item in items:
        name, example = str(item["name"]), str(item["example"]).strip()
        if not _PARAMETER.fullmatch(name) or name in parameters or not example:
            raise ValueError(f"Invalid script parameter {name!r}")
        parameters[name] = {"description": str(item["description"]).strip()[:160] or name, "example": example}
    return parameters


def _kill(process) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW, check=False)
    else:
        process.kill()
    process.wait(timeout=10)
