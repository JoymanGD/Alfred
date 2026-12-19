"""Rules that keep a multi-step task going until it is finished, and no longer than that."""

from __future__ import annotations

import time
from dataclasses import dataclass

# Looking again is useful after something changed. Other actions run once per task.
OBSERVING_ACTIONS = frozenset({
    "search_files", "list_directory", "file_info", "search_file_contents", "read_text_file", "list_trash",
    "read_web_page", "check_url_status", "download_status", "browser_list_tabs", "browser_select_tab",
    "browser_read_tab", "browser_find_elements", "browser_back", "list_browser_tabs", "list_windows", "list_processes",
    "list_audio_outputs", "current_time", "read_clipboard", "network_diagnostics", "list_reminders",
    "inspect_screen", "inspect_camera",
})
MAX_REPEATS = 4

REVIEW_ADVICE = {
    "unfinished": (
        "The reply was not sent: the steps do not show that the whole request is fulfilled. Do the missing part. "
        "If the steps do prove it, reply again and say what proves it."
    ),
    "gave_up": (
        "The reply was not sent: other ways remain. Find out how this is done with search_web_links and read_web_page, "
        "inspect the current state, or combine the actions differently. If Alfred's own actions cannot do it, "
        "hand it over with ask_codex. If it is truly impossible, "
        "say honestly what you tried and what is missing."
    ),
}


class TaskSuperseded(Exception):
    """The user replaced or stopped the running task."""

    def __init__(self, summary: str):
        super().__init__(summary)
        self.summary = summary


class TaskInBackground(TaskSuperseded):
    """The task goes on without Alfred, so that he can answer the next request."""


class Uncertain(str):
    """A result that may not be what was wanted, so the planner has to read it before anything is said."""


@dataclass(frozen=True)
class TaskLimits:
    max_steps: int = 20
    max_seconds: float = 300.0
    max_failures_in_a_row: int = 5
    max_reviews: int = 3

    def exceeded(self, observations: list[dict], started_at: float) -> str | None:
        steps = [item for item in observations if "review" not in item]
        if len(steps) >= self.max_steps:
            return f"{self.max_steps} steps"
        if time.monotonic() - started_at >= self.max_seconds:
            return f"{self.max_seconds:g} seconds"
        recent = steps[-self.max_failures_in_a_row:]
        if len(recent) == self.max_failures_in_a_row and all("error" in item for item in recent):
            return f"{self.max_failures_in_a_row} failures in a row"
        return None


def is_repetition(observations: list[dict], action: str, args: dict) -> bool:
    """Whether running this action again cannot bring anything new."""
    same = [item for item in observations
            if item.get("action") == action and args in (item.get("requested"), item.get("args"))]
    if not same:
        return False
    if len(same) >= MAX_REPEATS:
        return True
    if action not in OBSERVING_ACTIONS and any("result" in item for item in same):
        return True
    for item in reversed(observations):
        if item is same[-1]:
            return True
        if "result" in item:
            return False
    return True


def needs_codex(decider, request: str, conversation: list[dict], capabilities: dict[str, str]) -> bool:
    """Whether a new task is too complex for Alfred's own actions, judged before he tries."""
    try:
        return decider.choose(
            {"request": request, "recent_conversation": conversation[-4:], "alfred_capabilities": capabilities},
            "Who should do this new task: Alfred with a few of his listed capabilities, or a programming agent that can "
            "write and run scripts on this computer? Judge by the work that is needed, not by single words.",
            {
                "simple": "A few listed capabilities are enough, such as opening, playing, finding, reading, answering, "
                          "reminding, changing a setting, working in Alfred's browser or changing Alfred's own code.",
                "guarded": "The task deletes or overwrites the user's files, pays, or sends something to other people. "
                           "Each step needs Alfred's own confirmation.",
                "complex": "The listed capabilities do not offer it or would need very many steps, such as converting or "
                           "editing media, processing many files, calculating with data or creating a program.",
            },
            # When in doubt, Alfred tries himself.
            sensitive_choices={"complex"},
        ) == "complex"
    except Exception as exc:
        print(f"[CODEX] Alfred tries himself: {exc}")
        return False


def stands_alone(decider, request: str) -> bool:
    """Whether a request can be fulfilled the same way on another day, so that it is worth learning."""
    try:
        return decider.choose(
            {"request": request},
            "Would a person who did not hear the conversation before this request know what to do?",
            {
                "stands_alone": "Yes. It says by itself what is wanted, even if it leaves the details open.",
                "needs_conversation": "No. It continues, repeats, corrects or answers something, such as the next one, the "
                                      "same again, that one, or not like this.",
            },
            # When in doubt nothing is learned: a wrong skill does more harm than a missing one.
            sensitive_choices={"stands_alone"},
        ) == "stands_alone"
    except Exception as exc:
        print(f"[SKILLS] Not saved: {exc}")
        return False


def was_rejected(decider, request: str, previous: dict) -> bool:
    """Whether the user now says that the last task was in fact not done."""
    try:
        return decider.choose(
            {"previous_request": previous["request"], "what_alfred_did": previous["steps"], "new_message": request},
            "Alfred worked on previous_request. Does new_message say that the result was wrong or "
            "did not appear?",
            {
                "rejected": "It says that the wrong thing happened, that nothing happened or that a part is missing, or it "
                            "demands the same thing again because it was not done.",
                "accepted": "It is a new or further request, or a remark that does not doubt the result.",
            },
            sensitive_choices={"rejected"},
        ) == "rejected"
    except Exception as exc:
        print(f"[SKILLS] The last task counts as done: {exc}")
        return False


def is_struggling(observations: list[dict], failures: int = 3) -> bool:
    return len(observations) >= failures and all("error" in item for item in observations[-failures:])


def review_reply(decider, request: str, observations: list[dict], reply: str) -> str:
    """Compare the final reply with what was really done.

    ``unfinished`` and ``gave_up`` are objections, ``accept`` means that no review was possible.
    """
    steps = [{"action": item.get("action"), "args": str(item.get("args", ""))[:200],
              **({"error": item["error"][:300]} if "error" in item else {"result": str(item.get("result", ""))[:300]})}
             for item in observations[-8:] if "review" not in item]
    try:
        # Only a confident objection may prolong the task, otherwise the reply stands.
        verdict = decider.choose(
            {"request": request, "performed_steps": steps, "final_reply": reply},
            "Alfred wants to end the task with final_reply. Compare the request with the steps that were really "
            "performed. Is the task finished?",
            {
                "done": "The steps fulfil the whole request, or the reply contains the requested answer.",
                "needs_user": "Alfred cannot continue without a choice or permission that only the user can give, "
                              "or the request must not be carried out.",
                "unfinished": "A part of the request was not done, it was done in another way or place than the user asked, "
                              "or the reply claims or promises something that the steps do not show.",
                "gave_up": "The reply says that it failed, is impossible or is unknown, although other ways to do it "
                           "were not tried, or it asks the user for something that Alfred could find out or sensibly "
                           "assume himself.",
            },
            sensitive_choices={"unfinished", "gave_up"},
        )
    except Exception as exc:
        print(f"[ACTIONS] Final reply accepted without review: {exc}")
        return "accept"
    return verdict


def planner_view(observations: list[dict], detailed: int = 8, budget: int = 24000) -> list[dict]:
    """Recent steps with their results, older ones in brief."""
    view = []
    for age, item in enumerate(reversed(observations)):
        entry = {key: value for key, value in item.items() if key != "requested"}
        result = str(entry.get("result", ""))
        if result:
            entry["result"] = result[:max(0, min(8000, budget)) if age < detailed else 200]
            if len(result) > len(entry["result"]):
                entry["result_truncated"] = True
            if age < detailed:
                budget -= len(entry["result"])
        if age >= detailed and "args" in entry:
            entry["args"] = str(entry["args"])[:200]
        view.append(entry)
    return view[::-1]


class NewerRequests:
    """Notices what the user says while a task is running."""

    def __init__(self, context, request: str):
        self.decider = context.decider
        self.request = request
        self.turn = getattr(context, "turn", None)
        self.others_wait = False

    def replace_task(self) -> bool:
        while self.turn is not None and self.turn.next is not None:
            self.turn = self.turn.next
            if self.turn.text.strip():
                if self._stops(self.turn.text):
                    return True
                self.others_wait = True
        return False

    def _stops(self, text: str) -> bool:
        try:
            return self.decider.choose(
                {"running_task": self.request, "new_message": text},
                "Alfred is still working on running_task. What does new_message mean for that work?",
                {
                    "stop": "It asks to stop, cancel, pause, correct or replace the running task.",
                    "continue": "It is a separate request or remark that can wait until the running task is finished.",
                },
            ) == "stop"
        except Exception as exc:
            print(f"[ACTIONS] Could not judge the new message, so the task stops: {exc}")
            return True
