"""Persistent, semantically selected sequences of Alfred actions."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

from alfred.action_catalog import load_catalog


DEFAULT_SCENARIOS_DIR = Path(__file__).resolve().parent.parent / "scenarios"
_SAFE_NAME = re.compile(r"^[\w .-]+$", re.UNICODE)


def normalize_scenario(name: str, actions: list[dict]) -> dict:
    name = str(name).strip()
    if not name or len(name) > 80 or not _SAFE_NAME.fullmatch(name) or name in {".", ".."}:
        raise ValueError("Scenario name must contain only letters, numbers, spaces, dots, dashes or underscores")
    if not isinstance(actions, list) or not actions:
        raise ValueError("A scenario needs a non-empty list of actions")
    if len(actions) > 20:
        raise ValueError("A scenario can contain at most 20 actions")
    available = set(load_catalog()["actions"]) - {"create_scenario", "run_scenario"}
    normalized = []
    for index, item in enumerate(actions, 1):
        if not isinstance(item, dict) or item.get("action") not in available:
            raise ValueError(f"Scenario action {index} is not available")
        args = item.get("args", {})
        if not isinstance(args, dict):
            raise ValueError(f"Arguments for scenario action {index} must be an object")
        normalized.append({"action": item["action"], "args": args})
    return {"name": name, "actions": normalized}


def create_scenario(name: str, actions: list[dict], scenarios_dir: str | Path | None = None) -> Path:
    """Save a validated ordered action list as a new UTF-8 text file."""
    scenario = normalize_scenario(name, actions)
    directory = Path(scenarios_dir or DEFAULT_SCENARIOS_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{scenario['name']}.txt"
    with path.open("x", encoding="utf-8") as output:
        json.dump(scenario, output, ensure_ascii=False, indent=2)
        output.write("\n")
    return path


def scan_scenarios(scenarios_dir: str | Path | None = None) -> list[dict]:
    """Load all valid scenario text files; malformed files are ignored."""
    directory = Path(scenarios_dir or DEFAULT_SCENARIOS_DIR)
    if not directory.is_dir():
        return []
    scenarios = []
    for path in sorted(directory.glob("*.txt"), key=lambda item: item.name.casefold()):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            scenario = normalize_scenario(raw["name"], raw["actions"])
            scenario["path"] = str(path.resolve())
            scenarios.append(scenario)
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
    return scenarios


def select_scenario(context, scenarios_dir: str | Path | None = None) -> dict:
    """Select a scenario by semantic fit with the full recent user context."""
    scenarios = scan_scenarios(scenarios_dir)
    if not scenarios:
        raise ValueError("No scenarios are available")
    choices = {f"scenario_{index}": (
        f"Scenario {item['name']!r}; ordered actions: "
        + "; ".join(f"{step['action']} {json.dumps(step['args'], ensure_ascii=False)}" for step in item["actions"])
    ) for index, item in enumerate(scenarios)}
    choices["none"] = "No saved scenario fits the user's situation and conversational intent."
    selected = context.decider.choose(
        {"current_message": context.user_text, "recent_conversation": context.recent_history[-8:]},
        "Which saved scenario best fits what the user wants in the current conversational context? "
        "Reason about intent, references and prior turns; do not match keywords. Choose none if there is no clear fit.",
        choices,
    )
    if selected == "none" or selected not in choices:
        raise ValueError("No scenario matches the current context")
    return scenarios[int(selected.removeprefix("scenario_"))]


def run_scenario(
    context,
    perform_action: Callable[[str, dict], object],
    scenarios_dir: str | Path | None = None,
    *,
    scenario: dict | None = None,
) -> list[dict]:
    """Select a scenario and perform every action sequentially in stored order."""
    selected = scenario or select_scenario(context, scenarios_dir)
    results = []
    for step in selected["actions"]:
        result = perform_action(step["action"], dict(step["args"]))
        results.append({"action": step["action"], "args": dict(step["args"]), "result": result})
    return results
