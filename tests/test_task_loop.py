import json
import os
import queue
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from alfred.agent import AgentConfig, agent_loop
from alfred.computer_actions import ComputerActionRunner, _may_run_code
from alfred.conversation import ConversationMemory
from alfred.task_loop import TaskLimits, TaskSuperseded, Uncertain, is_repetition, planner_view
from alfred.surroundings import new_windows
from alfred.tools.system import SystemTool
from alfred.turns import TurnManager, UserRequest


class RuleDecider:
    """Answers by question, because the order of the calls is not what these tests are about."""

    def __init__(self, categories, reviews=(), message_means="continue", confirmation="approve"):
        self.categories = iter(categories)
        self.reviews = iter(reviews)
        self.message_means = message_means
        self.confirmation = confirmation
        self.reviewed = []

    def choose(self, subject, question, criteria, sensitive_choices=()):
        if "final_reply" in subject:
            self.reviewed.append(subject)
            answer = next(self.reviews, "done")
        elif "running_task" in subject:
            answer = self.message_means
        elif "requested_action" in subject:
            answer = self.confirmation
        elif "stands_alone" in criteria:
            answer = "stands_alone"
        else:
            answer = next(self.categories)
        assert answer in criteria, (answer, criteria)
        return answer


def make_context(plans, decider, turn=None, on_plan=None):
    plans = iter(plans)
    seen = []

    def chat(messages):
        seen.append(messages)
        if on_plan is not None:
            on_plan(len(seen))
        plan = next(plans)
        return {"message": {"content": plan if isinstance(plan, str) else json.dumps(plan, ensure_ascii=False)}}

    return SimpleNamespace(
        user_text="Сделай незнакомое дело", language="ru", recent_history=[], decider=decider, ollama_chat=chat,
        normalize_memory_text=str.strip, event_out_queue=queue.Queue(), turn=turn, seen=seen,
    )


def make_runner(directory, execute, **limits):
    runner = ComputerActionRunner(None, directory, limits=TaskLimits(**limits))
    runner._execute = lambda context, action, args: execute(action, args)
    return runner


def search(query):
    return {"action": "search_web_links", "args": {"query": query}}


class TaskLoopTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = folder.name

    def test_giving_up_early_leads_to_research_and_a_finished_task(self):
        ran = []
        decider = RuleDecider(["media_audio", "web_research", "web_research", "media_audio", "media_audio"],
                              reviews=["gave_up", "done"])
        context = make_context([
            {"action": "reply", "text": "Я не умею"},
            search("how to do it"),
            {"action": "read_web_page", "args": {"url": "https://example.com/howto"}},
            {"action": "set_volume", "args": {"percent": 30}},
            {"action": "reply", "text": "Готово"},
        ], decider)
        runner = make_runner(self.directory, lambda action, args: ran.append(action) or "ok")
        self.assertEqual(runner.run(context), "Готово")
        self.assertEqual(ran, ["search_web_links", "read_web_page", "set_volume"])
        self.assertIn("search_web_links", context.seen[1][1]["content"])
        self.assertTrue(context.event_out_queue.get_nowait().interim)

    def test_repeated_reply_without_new_steps_ends_the_task(self):
        decider = RuleDecider(["media_audio", "media_audio"], reviews=["unfinished", "unfinished"])
        context = make_context([{"action": "reply", "text": "Раз"}, {"action": "reply", "text": "Два"}], decider)
        self.assertEqual(make_runner(self.directory, None).run(context), "Два")
        self.assertEqual(len(decider.reviewed), 2)

    def test_failed_step_is_shown_to_the_planner_and_another_way_is_tried(self):
        def execute(action, args):
            if args["query"] == "first":
                raise RuntimeError("no network route")
            return "found"

        context = make_context([search("first"), search("first"), search("second"), {"action": "reply", "text": "Нашёл"}],
                               RuleDecider(["web_research"] * 4))
        self.assertEqual(make_runner(self.directory, execute).run(context), "Нашёл")
        observations = json.loads(context.seen[-1][1]["content"])["observations"]
        self.assertEqual(observations[0]["error"], "no network route")
        self.assertEqual(observations[0]["args"], {"query": "first"})
        self.assertIn("already done", observations[1]["error"])
        self.assertEqual(observations[2]["result"], "found")

    def test_codex_is_stopped_although_the_planner_leaves_out_the_arguments(self):
        for plan in ({"action": "stop_codex"}, {"action": "stop_codex", "args": None}):
            runner = ComputerActionRunner(None, self.directory)
            with patch.object(runner.codex, "stop", return_value=True) as stopped:
                self.assertEqual(runner.run(make_context([{**plan, "reply": "Остановил."}], RuleDecider([]))), "Остановил.")
                stopped.assert_called_once_with()

    def test_promise_made_in_advance_is_not_spoken_if_the_result_must_be_looked_at(self):
        context = make_context([{"action": "open_target", "args": {"target": "https://example.com"}, "reply": "Открыл проект."},
                                {"action": "reply", "text": "Открылся только Hub."}], RuleDecider([]))
        runner = make_runner(self.directory, lambda action, args: Uncertain('Windows that appeared: ["Unity Hub"]'))
        with patch.object(runner, "registry", SimpleNamespace(get_tool=lambda name: SystemTool())):
            self.assertEqual(runner.run(context), "Открылся только Hub.")
        self.assertIn("Unity Hub", context.seen[1][1]["content"])

    def test_what_opened_the_wrong_thing_is_not_done_again_after_an_objection(self):
        opened, hub = [], Uncertain('Windows that appeared: ["Unity Hub"]')
        def execute(action, args):
            opened.append(args["target"])
            return hub if "first" in args["target"] else "Opened"

        class Objecting(RuleDecider):
            def choose(self, subject, question, criteria, sensitive_choices=()):
                return "rejected" if "rejected" in criteria else super().choose(subject, question, criteria)

        first = {"action": "open_target", "args": {"target": "https://example.com/first"}}
        second = {"action": "open_target", "args": {"target": "https://example.com/second"}}
        runner = make_runner(self.directory, execute)
        with patch.object(runner, "registry", SimpleNamespace(get_tool=lambda name: SystemTool())), \
                patch.object(runner, "_codex_free", return_value=False), \
                patch.object(runner, "_report_unfinished", return_value="Не вышло."):
            # A task that ended without success counts as an attempt too.
            runner.limits = TaskLimits(max_failures_in_a_row=2)
            self.assertEqual(runner.run(make_context([first] * 3, Objecting([]))), "Не вышло.")
            context = make_context([first, second, {"action": "reply", "text": "Открыл."}], Objecting([]))
            self.assertEqual(runner.run(context), "Открыл.")
        self.assertEqual(opened, ["https://example.com/first", "https://example.com/second"])
        self.assertIn("did not do what", str(context.seen[1]))

    def test_one_tab_closes_at_once_and_several_need_consent(self):
        closed = []
        tabs = SimpleNamespace(titles=lambda numbers: [f"Tab {number}" for number in numbers], close=closed.append)
        for plan, expected in (({"tabs": [1]}, "Закрыл."), ({"tabs": 2}, "Закрыл."), ({"tabs": [1, 2]}, "Подтвердите")):
            runner = ComputerActionRunner(None, self.directory)
            runner.tabs = tabs
            context = make_context([{"action": "close_browser_tabs", "args": plan, "reply": "Закрыл."}], RuleDecider([]))
            self.assertIn(expected, runner.run(context))
        self.assertEqual(closed, [[1], [2]])

    def test_one_step_with_its_reply_needs_a_single_plan(self):
        context = make_context([{"action": "set_volume", "args": {"percent": 30}, "reply": "Сделал тише."}], RuleDecider([]))
        self.assertEqual(make_runner(self.directory, lambda action, args: "ok").run(context), "Сделал тише.")
        self.assertEqual(len(context.seen), 1)

    def test_prepared_reply_is_not_spoken_if_the_step_failed(self):
        def fail(action, args):
            raise RuntimeError("no device")

        context = make_context([{"action": "set_volume", "args": {"percent": 30}, "reply": "Сделал тише."},
                                {"action": "reply", "text": "Не нашёл устройство."}], RuleDecider([]))
        self.assertEqual(make_runner(self.directory, fail).run(context), "Не нашёл устройство.")

    def test_planner_knows_the_surroundings_and_thinks_only_after_trouble(self):
        chats = []

        def chat(kind, plan):
            def answer(messages):
                chats.append((kind, json.loads(messages[1]["content"])))
                return {"message": {"content": json.dumps(plan)}}
            return answer

        context = make_context([], RuleDecider([]))
        context.memory = "The user works on 3DGIT."
        context.ollama_structured_chat = chat("quick", search("x"))
        context.ollama_chat = chat("thorough", {"action": "reply", "text": "Готово"})

        def fail(action, args):
            raise RuntimeError("offline")

        with patch("alfred.computer_actions.describe", return_value={"installed_apps": ["Visual Studio Code"]}):
            self.assertEqual(make_runner(self.directory, fail).run(context), "Готово")
        self.assertEqual([kind for kind, _ in chats], ["quick", "quick", "thorough"])
        self.assertEqual(chats[0][1]["surroundings"]["installed_apps"], ["Visual Studio Code"])
        self.assertIn("3DGIT", chats[0][1]["what_alfred_remembers"])

    def test_session_remembers_what_was_done_but_no_private_text(self):
        conversation = ConversationMemory(8, str.strip)
        runner = make_runner(self.directory, lambda action, args: "ok")
        runner.conversation = conversation
        for action, args in (("open_target", {"target": "C:\\a.txt"}), ("write_clipboard", {"text": "secret"}),
                             ("list_windows", {})):
            runner._timed_execute(None, action, args)

        def fail(context, action, args):
            raise RuntimeError("no device")

        runner._execute = fail
        with self.assertRaises(RuntimeError):
            runner._timed_execute(None, "set_volume", {"percent": 5})
        self.assertEqual([item["action"] for item in conversation._active["actions"]],
                         ["open_target", "write_clipboard", "set_volume"])
        self.assertNotIn("secret", conversation.context())
        self.assertIn("no device", conversation.context())

    def test_long_context_leaves_room_for_the_results(self):
        context = make_context([{"action": "reply", "text": "Готово"}], RuleDecider([]))
        context.memory = "x" * 20000
        runner = make_runner(self.directory, None)
        runner._plan(context, "x", [{"action": "read_web_page", "args": {}, "result": "y" * 8000}] * 3)
        self.assertLess(sum(len(message["content"]) for message in context.seen[0]), 48000)

    def test_invalid_json_is_asked_for_again_at_once(self):
        context = make_context([{"action": "reply", "text": "Готово"}], RuleDecider([]))
        context.ollama_structured_chat = lambda messages: {"message": {"content": "{action: reply}"}}
        self.assertEqual(make_runner(self.directory, None).run(context), "Готово")

    def test_spoken_name_is_found_in_the_nearest_folder_first(self):
        root = Path(self.directory)
        for name in ("AppData/Deep/3dgit-cache", "Desktop/3DGIT"):
            (root / name).mkdir(parents=True)
        runner = ComputerActionRunner(None, self.directory)
        with patch.object(Path, "home", return_value=root):
            found = json.loads(runner._execute(None, "search_files", {"query": "3D-Git"}))["matches"]
        self.assertEqual([Path(item).name for item in found], ["3DGIT", "3dgit-cache"])

    def test_step_limit_ends_with_a_spoken_summary(self):
        context = make_context([search("1"), search("2"), search("3"), "Я нашёл две страницы, но не закончил."],
                               RuleDecider(["web_research"] * 9))
        runner = make_runner(self.directory, lambda action, args: "ok", max_steps=3)
        self.assertEqual(runner.run(context), "Я нашёл две страницы, но не закончил.")

    def test_time_and_failure_limits(self):
        self.assertIn("seconds", TaskLimits(max_seconds=1).exceeded([], time.monotonic() - 2))
        failures = [{"error": "x"}] * 5
        self.assertIn("failures", TaskLimits().exceeded(failures, time.monotonic()))
        self.assertIsNone(TaskLimits().exceeded([*failures[:4], {"result": "ok"}], time.monotonic()))

    def test_stop_request_prevents_the_planned_action(self):
        turns = TurnManager()
        turn = turns.begin("Сделай незнакомое дело")
        ran = []
        context = make_context([search("1"), search("2")], RuleDecider(["web_research"] * 2, message_means="stop"), turn,
                               on_plan=lambda count: turns.begin("Стоп") if count == 2 else None)
        with self.assertRaises(TaskSuperseded) as stopped:
            make_runner(self.directory, lambda action, args: ran.append(args["query"]) or "ok").run(context)
        self.assertEqual(ran, ["1"])
        self.assertIn("search_web_links", stopped.exception.summary)

    def test_separate_request_waits_for_the_task(self):
        turns = TurnManager()
        turn = turns.begin("Сделай незнакомое дело")
        context = make_context([search("1"), {"action": "reply", "text": "Готово"}], RuleDecider(["web_research"] * 2),
                               turn, on_plan=lambda count: turns.begin("А какая завтра погода?") if count == 1 else None)
        self.assertEqual(make_runner(self.directory, lambda action, args: "ok").run(context), "Готово")

    def test_words_spoken_before_the_question_are_not_consent(self):
        target = Path(self.directory) / "keep.txt"
        target.write_text("important", encoding="utf-8")
        turns = TurnManager()
        turn = turns.begin("Удали файл")
        runner = ComputerActionRunner(None, self.directory)
        context = make_context([{"action": "delete_path", "args": {"path": str(target)}}],
                               RuleDecider(["file_management"]), turn)
        context_early = make_context([], RuleDecider([]), turns.begin("да"))
        self.assertIn("Подтвердите", runner.run(context))
        self.assertEqual(runner.resolve_confirmation(context_early), "new_request")
        self.assertIsNone(runner.pending)
        self.assertTrue(target.exists())

    def test_confirmed_action_that_fails_returns_to_the_planner(self):
        target = Path(self.directory) / "file.txt"
        target.write_text("text", encoding="utf-8")

        def execute(action, args):
            raise PermissionError("file is in use")

        context = make_context([{"action": "move_to_trash", "args": {"path": str(target)}},
                                {"action": "reply", "text": "Файл занят другой программой"}],
                               RuleDecider(["file_management"] * 2))
        runner = make_runner(self.directory, execute)
        self.assertIn("Подтвердите", runner.run(context))
        self.assertEqual(runner.resolve_confirmation(context), "Файл занят другой программой")
        self.assertIn("file is in use", context.seen[-1][1]["content"])

    def test_repetition_rules(self):
        looked = {"action": "list_windows", "args": {}, "result": "a"}
        reminder = {"action": "create_reminder", "requested": {"text": "t"}, "args": {"text": "t", "due_at": "x"},
                    "result": "ok"}
        self.assertTrue(is_repetition([looked], "list_windows", {}))
        self.assertFalse(is_repetition([looked, reminder], "list_windows", {}))
        self.assertTrue(is_repetition([reminder, looked], "create_reminder", {"text": "t"}))
        self.assertTrue(is_repetition([looked, reminder] * 4, "list_windows", {}))

    def test_old_steps_are_shortened_for_the_planner(self):
        steps = [{"action": "a", "requested": {}, "args": {"n": n}, "result": "r" * 5000} for n in range(12)]
        view = planner_view(steps)
        self.assertEqual([len(item["result"]) for item in view[:4]], [200] * 4)
        self.assertEqual(len(view[-1]["result"]), 5000)
        self.assertLessEqual(sum(len(item["result"]) for item in view), 24000 + 800)
        self.assertTrue(all("requested" not in item for item in view))


class AgentTests(unittest.TestCase):
    def test_stopped_task_is_remembered_but_not_spoken(self):
        class Finished(BaseException):
            pass

        remembered, spoken = [], queue.Queue()
        memory = SimpleNamespace(append=lambda role, text: remembered.append((role, str(text))),
                                 context=lambda: "", recent_history=lambda limit: [])
        requests = iter([UserRequest("Найди и открой", TurnManager().begin("Найди и открой"))])

        def next_request():
            try:
                return next(requests)
            except StopIteration:
                raise Finished

        decider = SimpleNamespace(choose=lambda subject, question, criteria, **kwargs: "computer_actions")
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(ComputerActionRunner, "run", side_effect=TaskSuperseded("Я остановил задачу")), \
                self.assertRaises(Finished):
            agent_loop(SimpleNamespace(get=next_request), spoken, queue.Queue(), None, memory,
                       AgentConfig(directory, "", "", ""), None, decider, str.strip, lambda text: "ru",
                       None, None, None)
        self.assertEqual(remembered, [("user", "Найди и открой"), ("assistant", "Я остановил задачу")])
        self.assertTrue(spoken.empty())


class OpenTargetTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = folder.name
        self.system = SystemTool()
        self.runner = ComputerActionRunner(SimpleNamespace(get_tool=lambda name: self.system), self.directory)

    def test_web_address_is_never_searched_on_the_disk(self):
        with patch.object(Path, "rglob", side_effect=AssertionError("disk search")):
            for target, resolved in (("https://www.youtube.com/watch?v=1", "https://www.youtube.com/watch?v=1"),
                                     ("www.youtube.com", "https://www.youtube.com")):
                prepared = self.runner._prepare("open_target", {"target": target})
                self.assertEqual(prepared.args["resolved"], resolved)
                self.assertFalse(prepared.requires_confirmation)
                with patch("alfred.browser_window.webbrowser.open") as opened, \
                        patch("alfred.browser_window._Accessibility", side_effect=OSError("no browser")):
                    self.runner._execute(None, "open_target", prepared.args)
                opened.assert_called_once_with(resolved)

    def test_new_windows_are_reported_once_their_titles_settle(self):
        old = {"pid": 1, "title": "Old"}
        views = iter([[old], [old, {"pid": 2, "title": "Loading"}]])
        last = [old, {"pid": 2, "title": "Project"}]
        with patch("alfred.surroundings.open_windows", side_effect=lambda: next(views, last)):
            self.assertEqual(new_windows([old], seconds=5, settle=0.3), ["Project"])
        with patch("alfred.surroundings.open_windows", return_value=[old]):
            self.assertEqual(new_windows([old], seconds=0.3), [])

    def test_file_search_has_a_time_limit(self):
        def endless(path, pattern):
            while True:
                yield path / "other.txt"

        self.system.FILE_SEARCH_SECONDS = 0.05
        with patch.object(self.system, "_candidate_search_roots", return_value=[Path(self.directory)]), \
                patch.object(Path, "rglob", endless):
            self.assertIsNone(self.system._find_file_target("missing.txt"))

    def test_folder_opens_in_the_named_app(self):
        runner = ComputerActionRunner(SimpleNamespace(get_tool=lambda name: self.system), self.directory)
        apps = tuple({"name": name, "normalized_name": name.lower(), "path": f"C:\\menu\\{name}.lnk"}
                     for name in ("Visual Studio Code", "Windows PowerShell"))
        folder = str(Path(self.directory))
        with patch.object(self.system, "_get_app_candidates", return_value=apps), \
                patch("alfred.computer_actions._may_run_code", side_effect=lambda program: "PowerShell" in program), \
                patch("alfred.computer_actions.new_windows", return_value=["Start page"]), \
                patch("alfred.computer_actions.os.startfile", create=True) as started:
            prepared = runner._prepare("open_target", {"target": folder, "app": "visual studio code"})
            self.assertFalse(prepared.requires_confirmation)
            # The app may have ignored the folder, so the result says what is really on the screen.
            self.assertIn('Windows that appeared: ["Start page"]', runner._execute(None, "open_target", prepared.args))
            self.assertEqual(started.call_args.args[0], "C:\\menu\\Visual Studio Code.lnk")
            self.assertIn(folder, started.call_args.args[2])
            self.assertTrue(runner._prepare("open_target", {"target": folder, "app": "PowerShell"}).requires_confirmation)
            for args in ({"target": folder, "app": "Нет такой"}, {"target": "C:\\missing\\x", "app": "Visual Studio Code"}):
                with self.assertRaises((ValueError, OSError)):
                    runner._prepare("open_target", args)

    def test_page_replaces_the_current_tab_only_in_a_real_browser_window(self):
        runner = ComputerActionRunner(SimpleNamespace(get_tool=lambda name: self.system), self.directory)
        windows = [{"pid": 1, "name": "chrome", "title": "Video", "browser_window": 77}, {"pid": 2, "name": "Code", "title": "x"}]
        with patch("alfred.computer_actions.open_windows", return_value=windows), \
                patch("alfred.browser_window.show_in_current_tab", return_value="Next") as shown, \
                patch("alfred.browser_window._Accessibility", side_effect=OSError("no browser")), \
                patch("alfred.browser_window.webbrowser.open") as opened:
            prepared = runner._prepare("open_target", {"target": "https://example.com", "window": "77"})
            self.assertIn("SAME tab", runner._execute(None, "open_target", prepared.args))
            shown.assert_called_once_with(77, "https://example.com")
            opened.assert_not_called()
            prepared = runner._prepare("open_target", {"target": "https://example.com", "window": None})
            self.assertIn("NEW tab", runner._execute(None, "open_target", prepared.args))
            for window in (2, "chrome"):
                with self.assertRaisesRegex(ValueError, "77"):
                    runner._prepare("open_browser", {"query": "x", "window": window})

    def test_console_programs_count_as_able_to_run_code(self):
        windows = Path(os.environ["SystemRoot"])
        self.assertTrue(_may_run_code(str(windows / "System32" / "cmd.exe")))
        self.assertTrue(_may_run_code(str(windows / "missing.exe")))
        self.assertFalse(_may_run_code(str(windows / "explorer.exe")))

    def test_script_found_by_its_bare_name_still_needs_confirmation(self):
        for name in ("made_by_alfred.hta", "made_by_alfred.py"):
            script = Path(self.directory) / name
            script.write_text("x", encoding="utf-8")
            with patch.object(self.system, "_candidate_search_roots", return_value=[Path(self.directory)]):
                prepared = self.runner._prepare("open_target", {"target": name})
            self.assertTrue(prepared.requires_confirmation)
            self.assertEqual(prepared.args["target"], str(script))

    def test_windows_program_opens_by_name_but_a_stray_one_asks(self):
        with patch.object(self.system, "_resolve_target", side_effect=lambda target: target):
            for folder, asks in ((Path(r"C:\Windows\System32"), False), (Path(self.directory), True)):
                program = folder / "tool.exe"
                with patch("alfred.computer_actions.shutil.which", return_value=str(program)), \
                        patch.dict("os.environ", {"SystemRoot": r"C:\Windows"}), \
                        patch.object(Path, "exists", lambda path: path == program), \
                        patch("alfred.computer_actions._fingerprint", return_value=()):
                    prepared = self.runner._prepare("open_target", {"target": "tool"})
                self.assertEqual(prepared.requires_confirmation, asks)


if __name__ == "__main__":
    unittest.main()
