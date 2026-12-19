import json
import queue
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from alfred.codex_helper import CodexOutcome
from alfred.computer_actions import PLANNER_RULES, ComputerActionRunner
from alfred.conversation import ConversationMemory
from alfred.tools.music import MusicTool
from alfred.llm.base import GenerationCancelled
from alfred.maintenance import MemoryMaintenance
from alfred.skills import DECIDE, SkillStore, checked_template, literal_steps
from alfred.task_loop import TaskInBackground, TaskSuperseded
from alfred.turns import TurnManager

VIDEO_STEPS = [
    {"action": "search_web_links", "args": {"query": "youtube видео про котов"},
     "result": '[{"title": "Коты", "url": "https://www.youtube.com/watch?v=cats1"}]'},
    {"action": "open_target", "requested": {"target": "https://www.youtube.com/watch?v=cats1"},
     "args": {"target": "https://www.youtube.com/watch?v=cats1", "resolved": "x"}, "result": "Opened"},
]
VIDEO_TEMPLATE = {
    "title": "Открыть видео", "goal": "Открыть на ютубе видео на заданную тему",
    "parameters": {"topic": {"description": "тема видео", "example": "котов"}},
    "steps": [{"index": 0, "args": {"query": "youtube видео про {topic}"}}, {"index": 1, "args": {"target": DECIDE}}],
}
VOLUME_STEPS = [{"action": "set_volume", "args": {"percent": 30}, "result": "Set volume to 30%"}]
VOLUME_TEMPLATE = {
    "title": "Громкость", "goal": "Установить громкость",
    "parameters": {"level": {"description": "громкость в процентах", "example": 30}},
    "steps": [{"index": 0, "args": {"percent": "{level}"}}],
}

SCRIPT = """import json, sys
from pathlib import Path
data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
text = Path(data["source"]).read_text(encoding="utf-8")
with open(data["target"], "x", encoding="utf-8") as output:
    output.write(text.upper())
print("Записано")
"""


def answering(*replies):
    replies = iter(replies)

    def chat(messages, cancel=None):
        reply = next(replies)
        return {"message": {"content": reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)}}

    return chat


class FakeDecider:
    def __init__(self, fit="same", skill="skill_0", verdicts=(), categories=(), weight="simple", consent="approve",
                 alone="stands_alone"):
        self.alone = alone
        self.weight, self.consent = weight, consent
        self.fit, self.skill, self.verdicts, self.categories = fit, skill, iter(verdicts), iter(categories)
        self.questions = []

    def choose(self, subject, question, criteria, sensitive_choices=()):
        if "final_reply" in subject:
            answer = next(self.verdicts, "done")
        elif "skill_steps" in subject:
            if self.fit == "unsure":
                raise ValueError("Low confidence")
            answer = self.fit
        elif "none" in criteria:
            self.questions.append(criteria)
            answer = self.skill if self.skill in criteria else "none"
        elif "requested_action" in subject:
            answer = self.consent
        elif "stands_alone" in criteria:
            answer = self.alone
        elif "complex" in criteria:
            self.weighed = getattr(self, "weighed", 0) + 1
            answer = self.weight
        else:
            answer = next(self.categories)
        assert answer in criteria, (answer, criteria)
        return answer


class SkillCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.store = SkillStore(self.folder / "skills")

    def known(self, request, steps, template):
        skill_id = self.store.learn(request, steps)
        self.store.generalize_next(answering(template))
        return skill_id

    def context(self, text, decider, plans=(), quick=()):
        self.seen = []
        plan = answering(*plans)

        def chat(messages):
            self.seen.append(messages)
            return plan(messages)

        short = answering(*quick)
        return SimpleNamespace(
            user_text=text, language="ru", recent_history=[], decider=decider, ollama_chat=chat, turn=None,
            ollama_structured_chat=lambda messages: (chat if messages[0]["content"].startswith(PLANNER_RULES) else short)(messages),
            normalize_memory_text=str.strip, event_out_queue=queue.Queue())

    def runner(self, execute):
        runner = ComputerActionRunner(None, str(self.folder), skills=self.store)
        self.ran = []

        def perform(context, action, args):
            self.ran.append((action, args))
            return execute(action, args)

        runner._execute = perform
        return runner


class TemplateTests(SkillCase):
    def test_template_must_reproduce_the_steps_that_worked(self):
        original = literal_steps("Открой видео про котов", VIDEO_STEPS)
        self.assertEqual(original[1]["sources"], {"target": 0})
        good = checked_template(original, VIDEO_TEMPLATE)
        self.assertEqual(good["steps"][0]["args"], {"query": "youtube видео про {topic}"})
        broken = {**VIDEO_TEMPLATE, "steps": [{"index": 0, "args": {"query": "про {topic}"}}, VIDEO_TEMPLATE["steps"][1]]}
        with self.assertRaisesRegex(ValueError, "original value"):
            checked_template(original, broken)

    def test_link_found_for_one_topic_is_not_reused_for_another(self):
        original = literal_steps("Открой видео про котов", VIDEO_STEPS)
        careless = {**VIDEO_TEMPLATE, "steps": [VIDEO_TEMPLATE["steps"][0], {"index": 1, "args": VIDEO_STEPS[1]["requested"]}]}
        self.assertEqual(checked_template(original, careless)["steps"][1]["args"], {"target": DECIDE})

    def test_steps_with_an_effect_or_needed_results_cannot_be_dropped(self):
        original = literal_steps("Открой видео про котов", VIDEO_STEPS)
        with self.assertRaisesRegex(ValueError, "keep that step"):
            checked_template(original, {"steps": [VIDEO_TEMPLATE["steps"][1]]})
        with self.assertRaisesRegex(ValueError, "cannot be left out"):
            checked_template(original, {**VIDEO_TEMPLATE, "steps": [VIDEO_TEMPLATE["steps"][0]]})

    def test_process_numbers_are_never_stored(self):
        steps = [{"action": "list_windows", "args": {}, "result": '[{"pid": 4242}]'},
                 {"action": "window_control", "args": {"pid": 4242, "name": "a.exe", "operation": "minimize"}, "result": "ok"}]
        self.store.learn("Сверни окно", steps)
        saved = json.loads(next((self.folder / "skills").glob("*.json")).read_text(encoding="utf-8"))
        self.assertEqual(saved["steps"][1]["args"]["pid"], DECIDE)


class StoreTests(SkillCase):
    def test_skill_survives_a_restart_and_is_listed(self):
        self.known("Открой видео про котов", VIDEO_STEPS, VIDEO_TEMPLATE)
        self.assertFalse(self.store.has_work())
        listed = SkillStore(self.folder / "skills").list_skills()
        self.assertEqual((listed[0]["title"], listed[0]["inputs"]), ("Открыть видео", ["тема видео"]))

    def test_secrets_and_plain_questions_are_not_learned(self):
        password = [{"action": "browser_fill_element", "args": {"element_id": "alfred-1", "text": "secret"}, "result": "ok"}]
        question = [{"action": "web_answer", "args": {"question": "Кто это?"}, "result": "Ответ"}]
        failed = [{"action": "set_volume", "args": {"percent": 30}, "error": "no device"}]
        for steps in (password, question, failed, []):
            self.assertIsNone(self.store.learn("Сделай", steps))

    def test_same_task_is_stored_once_and_one_off_tasks_are_forgotten(self):
        self.assertEqual(self.store.learn("Громкость 30", VOLUME_STEPS), self.store.learn("Сделай 30", VOLUME_STEPS))
        self.store.generalize_next(answering({"reusable": False}))
        self.assertEqual(self.store.list_skills(), [])

    def test_rejected_template_leaves_the_literal_steps_usable(self):
        skill_id = self.store.learn("Громкость 30", VOLUME_STEPS)
        self.store.generalize_next(answering("not json", {"steps": [{"index": 7, "args": {}}]}))
        self.assertFalse(self.store.has_work())
        self.assertEqual(self.store._skills[skill_id]["steps"][0]["args"], {"percent": 30})

    def test_unavailable_model_is_not_asked_forever(self):
        self.store.learn("Громкость 30", VOLUME_STEPS)

        def broken(messages):
            raise RuntimeError("down")

        for _ in range(3):
            self.assertTrue(self.store.has_work())
            with self.assertRaises(RuntimeError):
                self.store.generalize_next(broken)
        self.assertFalse(self.store.has_work())

    def test_interrupted_generalization_is_repeated_later(self):
        self.store.learn("Громкость 30", VOLUME_STEPS)

        def interrupted(messages):
            raise GenerationCancelled()

        with self.assertRaises(GenerationCancelled):
            self.store.generalize_next(interrupted)
        self.assertTrue(self.store.has_work())

    def test_many_skills_are_searched_in_groups(self):
        for number in range(20):
            self.store.learn(f"Громкость {number}", [{"action": "set_volume", "args": {"percent": number}, "result": "ok"}])
        decider = FakeDecider()
        self.assertEqual(self.store.recall(self.context("Громкость", decider), "Громкость").fit, "same")
        self.assertEqual([len(options) - 1 for options in decider.questions], [12, 8, 2])

    def test_oldest_skill_gives_way_when_the_store_is_full(self):
        store = SkillStore(self.folder / "small", max_skills=2)
        for number in range(3):
            store.learn(f"Громкость {number}", [{"action": "set_volume", "args": {"percent": number}, "result": "ok"}])
            time.sleep(0.002)
        self.assertEqual([item["title"] for item in store.list_skills()], ["Громкость 1", "Громкость 2"])


class ReplayTests(SkillCase):
    def test_changed_value_runs_at_once_without_planning(self):
        self.known("Громкость на тридцать", VOLUME_STEPS, VOLUME_TEMPLATE)
        context = self.context("Громкость на пятьдесят", FakeDecider(), quick=[{"level": 50}, {"reply": "Громкость пятьдесят."}])
        self.assertEqual(self.runner(lambda action, args: "ok").run(context), "Громкость пятьдесят.")
        self.assertEqual(self.ran, [("set_volume", {"percent": 50.0})])
        self.assertEqual(self.seen, [])
        self.assertEqual(self.store.list_skills()[0]["uses"], 1)

    def test_only_the_value_that_must_be_found_is_planned(self):
        self.known("Открой видео про котов", VIDEO_STEPS, VIDEO_TEMPLATE)
        context = self.context(
            "Открой видео про собак", FakeDecider(),
            plans=[{"action": "open_target", "args": {"target": "https://www.youtube.com/watch?v=dogs"}}],
            quick=[{"topic": "собак"}, {"reply": "Открыл."}])
        self.assertEqual(self.runner(lambda action, args: "dogs").run(context), "Открыл.")
        self.assertEqual(self.ran[0], ("search_web_links", {"query": "youtube видео про собак"}))
        self.assertEqual(self.ran[1][1]["target"], "https://www.youtube.com/watch?v=dogs")
        self.assertEqual(len(self.seen), 1)

    def test_related_task_is_planned_with_the_old_steps_as_a_recipe(self):
        self.known("Громкость на тридцать", VOLUME_STEPS, VOLUME_TEMPLATE)
        for fit in ("similar", "unsure"):
            context = self.context("Тише и поставь джаз", FakeDecider(fit, categories=["media_audio"]),
                                   plans=[{"action": "reply", "text": "Что сделать первым?"}])
            self.runner(lambda action, args: "ok").run(context)
            self.assertIn("known_recipe", json.loads(self.seen[0][1]["content"]))
            self.assertEqual(self.ran, [])

    def test_unrelated_request_ignores_skills(self):
        self.known("Громкость на тридцать", VOLUME_STEPS, VOLUME_TEMPLATE)
        for decider in (FakeDecider(skill="none", categories=["clipboard"]), FakeDecider("different", categories=["clipboard"])):
            context = self.context("Что в буфере?", decider, plans=[{"action": "reply", "text": "Пусто"}])
            self.runner(lambda action, args: "ok").run(context)
            self.assertNotIn("known_recipe", json.loads(self.seen[0][1]["content"]))

    def test_failed_skill_is_replaced_by_the_way_that_worked(self):
        old = self.known("Громкость на тридцать", VOLUME_STEPS, VOLUME_TEMPLATE)

        def execute(action, args):
            if action == "set_volume":
                raise RuntimeError("no such device")
            return "Completed volume_down"

        context = self.context(
            "Громкость на двадцать", FakeDecider(categories=["media_audio"] * 2), quick=[{"level": 20}],
            plans=[{"action": "music_control", "args": {"operation": "volume_down"}}, {"action": "reply", "text": "Убавил"}])
        self.assertEqual(self.runner(execute).run(context), "Убавил")
        self.assertNotIn(old, self.store._skills)
        (skill,) = self.store._skills.values()
        self.assertEqual([step["action"] for step in skill["steps"]], ["music_control"])

    def test_skill_never_skips_a_confirmation(self):
        steps = [{"action": "move_to_trash", "args": {"path": str(self.folder / "a.txt")}, "result": "ok"}]
        template = {"title": "В корзину", "goal": "Переместить файл в корзину",
                    "parameters": {"path": {"description": "путь", "example": str(self.folder / "a.txt")}},
                    "steps": [{"index": 0, "args": {"path": "{path}"}}]}
        self.known("Убери a.txt", steps, template)
        target = self.folder / "b.txt"
        target.write_text("x", encoding="utf-8")
        context = self.context("Убери b.txt", FakeDecider(), quick=[{"path": str(target)}, {"reply": "Убрал."}])
        runner = self.runner(lambda action, args: "ok")
        self.assertIn(str(target), runner.run(context))
        self.assertEqual(self.ran, [])
        self.assertEqual(runner.resolve_confirmation(context), "Убрал.")
        self.assertEqual(self.ran[0][0], "move_to_trash")
        self.assertEqual(self.store.list_skills()[0]["uses"], 1)

    def test_finished_task_is_learned_but_an_unreviewed_one_is_not(self):
        for verdict, learned in (("needs_user", 0), ("done", 1)):
            context = self.context("Громкость 30", FakeDecider(verdicts=[verdict], categories=["media_audio"] * 2),
                                   plans=[{"action": "set_volume", "args": {"percent": 30}}, {"action": "reply", "text": "Готово"}])
            self.runner(lambda action, args: "ok").run(context)
            self.assertEqual(len(self.store.list_skills()), learned)


    def test_way_that_the_user_calls_wrong_is_forgotten_and_not_repeated(self):
        class Objecting(FakeDecider):
            def choose(self, subject, question, criteria, sensitive_choices=()):
                if "rejected" in criteria:
                    return "rejected" if "просто" in subject["new_message"] else "accepted"
                return super().choose(subject, question, criteria, sensitive_choices)

        runner = self.runner(lambda action, args: "ok")
        plans = [{"action": "set_volume", "args": {"percent": 30}, "reply": "Открыл проект."}]
        runner.run(self.context("Открой проект", Objecting(skill="none"), plans=plans))
        self.assertEqual(len(self.store.list_skills()), 1)
        context = self.context("Ты просто запустил программу", Objecting(skill="none", alone="needs_conversation"),
                               plans=[{"action": "reply", "text": "Ищу другой способ."}])
        runner.run(context)
        self.assertEqual(self.store.list_skills(), [])
        self.assertIn("Do not repeat", context.memory)
        # Without an objection it stays, and nothing is judged twice.
        runner.run(self.context("Открой проект", Objecting(skill="none"), plans=plans))
        context = self.context("Теперь потише", Objecting(skill="none"), plans=[{"action": "reply", "text": "Да"}])
        runner.run(context)
        self.assertEqual(len(self.store.list_skills()), 1)
        self.assertNotIn("Do not repeat", getattr(context, "memory", ""))


class CodexOfferTests(SkillCase):
    class Codex:
        def __init__(self, outcome):
            self.outcome, self.tasks = outcome, []

        def available(self):
            return True

        def status(self):
            return {"running": False}

        workspace = None

        def start(self, task, language, on_finished):
            self.tasks.append(task)
            on_finished(self.outcome)

    def offer(self, outcome, workspace=None):
        remembered = []
        runner = self.runner(lambda action, args: "ok")
        runner.codex = self.Codex(outcome)
        runner.codex.workspace = workspace
        runner.remember = lambda role, text: remembered.append(text)
        context = self.context(
            "Сделай из видео гифку", FakeDecider(verdicts=["gave_up"], categories=["file_discovery"]),
            plans=[{"action": "reply", "text": "Не могу."}],
            quick=[{"task": "Сконвертируй C:\\cat.mp4 в GIF"}])
        question = runner.run(context)
        self.assertEqual(runner.codex.tasks, [])
        self.assertIn("Не могу.", question)
        self.assertIn("C:\\cat.mp4", question)
        self.assertIn("Передал", runner.resolve_confirmation(context))
        self.assertEqual(runner.codex.tasks, ["Сконвертируй C:\\cat.mp4 в GIF"])
        return context, remembered

    def test_failed_task_goes_to_codex_after_one_confirmation_and_is_learned(self):
        context, remembered = self.offer(CodexOutcome(True, "Гифка лежит рядом с видео."))
        self.assertEqual(remembered, ["Codex закончил. Гифка лежит рядом с видео."])
        spoken = [context.event_out_queue.get_nowait() for _ in range(context.event_out_queue.qsize())]
        self.assertEqual(spoken[-1], remembered[0])
        (skill,) = self.store._skills.values()
        self.assertEqual([step["action"] for step in skill["steps"]], ["ask_codex"])

    def new_task(self, decider, plans=(), quick=({"task": "Сконвертируй C:\\cat.mp4 в GIF."},), execute=None):
        runner = self.runner(execute or (lambda action, args: "ok"))
        runner.codex = self.Codex(CodexOutcome(True, "Готово."))
        context = self.context("Сделай из видео гифку", decider, plans=plans, quick=quick)
        return runner, context, runner.run(context)

    def test_new_complex_task_goes_to_codex_before_alfred_tries(self):
        runner, context, question = self.new_task(FakeDecider(weight="complex"))
        self.assertEqual(question, "Такого я ещё не делал, Codex справится быстрее. "
                                   "Передать ему задачу: Сконвертируй C:\\cat.mp4 в GIF?")
        self.assertEqual((self.seen, self.ran, runner.codex.tasks), ([], [], []))
        runner.resolve_confirmation(context)
        self.assertEqual(len(runner.codex.tasks), 1)

    def test_simple_and_guarded_tasks_stay_with_alfred(self):
        for weight in ("simple", "guarded"):
            runner, _, reply = self.new_task(FakeDecider(weight=weight, categories=["media_audio"]),
                                             plans=[{"action": "reply", "text": "Готово"}])
            self.assertEqual(reply, "Готово")
            self.assertIsNone(runner.pending)

    def test_user_can_decline_codex_or_let_alfred_try(self):
        runner, context, _ = self.new_task(FakeDecider(weight="complex", consent="reject"))
        self.assertEqual(runner.resolve_confirmation(context), "Отменено.")
        decider = FakeDecider(weight="complex", consent="do_it_yourself", categories=["media_audio"])
        runner, context, _ = self.new_task(decider, plans=[{"action": "reply", "text": "Сделал сам"}])
        self.assertEqual(runner.resolve_confirmation(context), "Сделал сам")
        self.assertEqual(decider.weighed, 1)
        self.assertEqual(runner.codex.tasks, [])

    def test_known_skill_is_used_without_asking_who_should_do_it(self):
        self.known("Громкость на тридцать", VOLUME_STEPS, VOLUME_TEMPLATE)
        decider = FakeDecider(weight="complex")
        runner, _, reply = self.new_task(decider, quick=({"level": 50}, {"reply": "Готово."}))
        self.assertEqual(reply, "Готово.")
        self.assertFalse(hasattr(decider, "weighed"))

    def test_three_failures_lead_to_codex_instead_of_more_attempts(self):
        def fail(action, args):
            raise RuntimeError("no")

        plans = [{"action": "play_music", "args": {"query": str(number)}} for number in range(3)]
        runner, _, question = self.new_task(
            FakeDecider(categories=["media_audio"] * 3), plans=plans, execute=fail)
        self.assertEqual(len(self.ran), 3)
        self.assertEqual(question, "Сам я не справился. Подтвердите действие: передать Codex задачу: "
                                   "Сконвертируй C:\\cat.mp4 в GIF. Выполнить?")
        self.assertEqual(runner.pending.action, "ask_codex")

    def solved_by_codex(self, script=SCRIPT):
        notebook = self.folder / "notebook"
        notebook.mkdir(exist_ok=True)
        (notebook / "shout.py").write_text(script, encoding="utf-8")
        return self.offer(CodexOutcome(True, "Готово.", {
            "script": "shout.py", "title": "Крупные буквы", "goal": "Записать текст файла крупными буквами",
            "parameters": [{"name": "source", "description": "исходный файл", "example": "C:\\cat.txt"},
                           {"name": "target", "description": "новый файл", "example": "C:\\big.txt"}]}), notebook)

    def repeat(self, source, target, **options):
        """A similar request. Only the real script runs, and no Codex is available."""
        runner = ComputerActionRunner(None, str(self.folder), skills=self.store)
        context = self.context("Теперь то же самое с собакой", FakeDecider(**options),
                               quick=[{"source": str(source), "target": str(target)}, {"reply": "Сделал."}])
        return runner, context, runner.run(context)

    def test_task_solved_by_codex_is_repeated_by_alfred_alone_with_other_values(self):
        _, remembered = self.solved_by_codex()
        self.assertIn("справлюсь сам", remembered[0])
        self.assertFalse(self.store.has_work())
        source, target = self.folder / "собака & 100%.txt", self.folder / "big.txt"
        source.write_text("гав", encoding="utf-8")
        runner, context, question = self.repeat(source, target)
        self.assertIn("Крупные буквы", question)
        self.assertIn(str(source), question)
        self.assertFalse(target.exists())
        self.assertEqual(runner.resolve_confirmation(context), "Сделал.")
        self.assertEqual(target.read_text(encoding="utf-8"), "ГАВ")
        self.assertEqual(self.seen, [])
        self.assertEqual(self.store.list_skills()[0]["uses"], 1)

    def test_failed_script_hands_over_to_the_planner_with_its_error(self):
        self.solved_by_codex()
        runner, context, question = self.repeat(self.folder / "missing.txt", self.folder / "big.txt",
                                                categories=["file_discovery"], verdicts=["needs_user"])
        context.ollama_chat = lambda messages: self.seen.append(messages) or {
            "message": {"content": '{"action":"reply","text":"Нет такого файла, какой взять?"}'}}
        self.assertEqual(runner.resolve_confirmation(context), "Нет такого файла, какой взять?")
        self.assertIn("missing.txt", self.seen[0][1]["content"])
        self.assertIn("The script failed", self.seen[0][1]["content"])

    def test_project_opened_by_codex_is_opened_again_by_its_spoken_name(self):
        desktop, notebook = self.folder / "Desktop", self.folder / "notebook"
        for path in (desktop / "3DGIT", desktop / "Alfred", notebook):
            path.mkdir(parents=True)
        (notebook / "open_project.py").write_text("print('ok')", encoding="utf-8")
        self.store.learn_script("Альфред, открой в WES-коде проект 3D-Git.", notebook, {
            "script": "open_project.py", "title": "Открытие проекта", "goal": "Открыть папку проекта в приложении",
            "parameters": [{"name": "project_path", "description": "Папка проекта.", "example": str(desktop / "3DGIT")},
                           {"name": "wait_seconds", "description": "Сколько ждать.", "example": "10"}]})
        for value, expected in (("3D-Git", "3DGIT"), (str(desktop / "3DGIT"), "3DGIT"), ("Alfred", "Alfred")):
            with self.subTest(value=value):
                runner = ComputerActionRunner(None, str(self.folder), skills=self.store)
                context = self.context("Открой проект", FakeDecider(), quick=[{"project_path": value, "wait_seconds": "10"}])
                question = runner.run(context)
                self.assertEqual(runner.pending.args["inputs"],
                                 {"project_path": str(desktop / expected), "wait_seconds": "10"})
                self.assertIn(expected, question)
                self.assertNotIn("Сколько ждать", question)
                self.assertEqual(self.seen, [])
        context = self.context("Открой проект", FakeDecider(), quick=[{"project_path": "Другой", "wait_seconds": "10"}])
        self.assertEqual(self.store.recall(context, "Открой проект").fit, "similar")

    def test_changed_script_is_not_run(self):
        self.solved_by_codex()
        (path,) = (self.folder / "skills" / "scripts").glob("*.py")
        path.write_text("print('something else')", encoding="utf-8")
        runner = ComputerActionRunner(None, str(self.folder), skills=self.store)
        with self.assertRaisesRegex(ValueError, "changed"):
            runner._prepare("run_learned_script", {"script": path.name, "inputs": {"source": "a", "target": "b"}})

    def test_stop_ends_a_running_script(self):
        self.solved_by_codex("import time\ntime.sleep(60)\n")
        runner, context, _ = self.repeat("a", "b")
        turns = TurnManager()
        context.turn = turns.begin("да")
        context.decider.choose = lambda subject, question, criteria, **kwargs: "stop" if "stop" in criteria else "approve"
        runner.pending.asked_at = 0
        timer = threading.Timer(0.5, turns.begin, ["Стоп"])
        timer.start()
        started_at = time.monotonic()
        with self.assertRaises(TaskSuperseded):
            runner.resolve_confirmation(context)
        self.assertLess(time.monotonic() - started_at, 15)
        self.assertEqual(self.store._skills[self.store.list_skills()[0]["id"]]["failures"], 0)

    def test_planner_finds_a_skill_that_the_quick_choice_missed(self):
        self.solved_by_codex("print('Проект открыт.')\n")
        skill = self.store.list_skills()[0]
        shown = []

        def plan(messages):
            shown.append(json.loads(messages[1]["content"]))
            step = shown[0]["learned_skills"][0]["steps"][0]
            answer = ({"action": "reply", "text": "Открыл."} if shown[-1]["observations"] else
                      {"action": step["action"], "args": {**step["args"], "inputs": {"source": "a", "target": "b"}}})
            return {"message": {"content": json.dumps(answer, ensure_ascii=False)}}

        runner = ComputerActionRunner(None, str(self.folder), skills=self.store, codex_first=False)
        context = self.context("Открой проект", FakeDecider(skill="none"))
        context.ollama_structured_chat = context.ollama_chat = plan
        self.assertIn("Крупные буквы", runner.run(context))
        self.assertEqual(runner.resolve_confirmation(context), "Открыл.")
        # It is the same skill, so it is used once more and not learned twice.
        self.assertEqual([(item["id"], item["uses"]) for item in self.store.list_skills()], [(skill["id"], 1)])

    def waiting_script(self, script):
        """Start a slow script and let the user ask something else meanwhile."""
        self.solved_by_codex(script)
        runner, context, _ = self.repeat("a", "b")
        turns, remembered = TurnManager(), []
        runner.remember = lambda role, text: remembered.append(text)
        context.turn = turns.begin("да")
        context.decider.choose = lambda subject, question, criteria, **kwargs: "continue" if "stop" in criteria else "approve"
        runner.pending.asked_at = 0
        timer = threading.Timer(0.3, turns.begin, ["Подскажи дебют в шахматах"])
        timer.start()
        started_at = time.monotonic()
        with self.assertRaises(TaskInBackground):
            runner.resolve_confirmation(context)
        self.assertLess(time.monotonic() - started_at, 5)
        return runner, context, remembered

    def wait_until(self, condition):
        deadline = time.monotonic() + 10
        while not condition() and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue(condition())

    def test_other_questions_do_not_wait_for_a_slow_script(self):
        for script, spoken, uses in (("import time\ntime.sleep(2)\nprint('Проект открыт.')\n", "Проект открыт.", 1),
                                     ("import time\ntime.sleep(2)\nprint('Нет папки')\nraise SystemExit(1)\n", "Не получилось", 0)):
            with self.subTest(spoken=spoken):
                for item in self.store.list_skills():
                    self.store.forget(item["id"])
                runner, context, remembered = self.waiting_script(script)
                self.assertEqual(remembered, [])
                with self.assertRaisesRegex(RuntimeError, "still running"):
                    runner._run_script(context, {"script": "x", "inputs": {}})
                self.wait_until(lambda: remembered)
                self.assertIn(spoken, remembered[0])
                self.assertIsNone(runner._background)
                self.assertEqual(self.store.list_skills()[0]["uses"], uses)

    def test_script_in_the_background_can_be_stopped(self):
        runner, context, remembered = self.waiting_script("import time\ntime.sleep(60)\n")
        self.assertIn("Stopped the script", runner._execute(context, "stop_codex", {}))
        self.wait_until(lambda: runner._background is None)
        self.assertEqual(remembered, [])

    def test_unusable_script_falls_back_to_asking_codex(self):
        _, remembered = self.solved_by_codex("def (")
        self.assertNotIn("справлюсь сам", remembered[0])
        (skill,) = self.store._skills.values()
        self.assertEqual([step["action"] for step in skill["steps"]], ["ask_codex"])

    def test_script_outside_the_notebook_is_refused_and_files_go_with_the_skill(self):
        (self.folder / "evil.py").write_text("pass", encoding="utf-8")
        notebook = self.folder / "notebook"
        notebook.mkdir()
        for name in ("../evil.py", str(self.folder / "evil.py"), "missing.py", "run.bat"):
            with self.assertRaises(ValueError):
                self.store.learn_script("x", notebook, {"script": name, "title": "t", "goal": "g", "parameters": []})
        self.solved_by_codex()
        self.assertEqual(len(list((self.folder / "skills" / "scripts").iterdir())), 2)
        self.store.forget(self.store.list_skills()[0]["id"])
        self.assertEqual(list((self.folder / "skills" / "scripts").iterdir()), [])

    def test_failure_of_codex_is_reported_and_not_learned(self):
        _, remembered = self.offer(CodexOutcome(False, "Нет ffmpeg."))
        self.assertEqual(remembered, ["Codex не справился. Нет ffmpeg."])
        self.assertEqual(self.store.list_skills(), [])


class NoPreparedSkillsTests(SkillCase):
    def test_everything_is_learned_including_simple_commands(self):
        self.assertEqual(self.store.list_skills(), [])
        context = self.context("Сделай потише", FakeDecider(), plans=[
            {"action": "music_control", "args": {"operation": "volume_down"}, "reply": "Сделал потише."}])
        self.assertEqual(self.runner(lambda action, args: "ok").run(context), "Сделал потише.")
        context = self.context("Потише", FakeDecider(), quick=[{"reply": "Стало тише."}])
        self.assertEqual(self.runner(lambda action, args: "ok").run(context), "Стало тише.")
        self.assertEqual(self.ran, [("music_control", {"operation": "volume_down"})])
        self.assertEqual(self.seen, [], "the second time needs no planning")

    def test_value_left_out_is_found_in_the_surroundings(self):
        self.known("Громкость на тридцать", VOLUME_STEPS, VOLUME_TEMPLATE)
        asked = []

        def quick(messages):
            payload = json.loads(messages[1]["content"])
            if "new_request" not in payload:
                return {"message": {"content": '{"reply": "Готово."}'}}
            asked.append("surroundings" in payload)
            return {"message": {"content": json.dumps({"level": 60 if asked[-1] else None})}}

        context = self.context("Громкость как обычно", FakeDecider())
        context.ollama_structured_chat = quick
        self.assertEqual(self.runner(lambda action, args: "ok").run(context), "Готово.")
        self.assertEqual((asked, self.ran[0][1]["percent"]), ([False, True], 60))

    def test_request_that_depends_on_the_conversation_is_not_learned(self):
        context = self.context("Да, следующее включи", FakeDecider(alone="needs_conversation"), plans=[
            {"action": "open_youtube_video", "args": {"query": "коты"}, "reply": "Включил."}])
        self.assertEqual(self.runner(lambda action, args: "ok").run(context), "Включил.")
        self.assertEqual(self.store.list_skills(), [])

    def test_video_is_found_and_opened(self):
        music = MusicTool(None)
        page = "".join(f'"videoRenderer":{{"videoId":"{name * 11}","x":{{}},"title":{{"runs":[{{"text":"Кот \\"{name}\\""}}]' for name in "abb")
        context = SimpleNamespace(fetch_url=lambda url: page)
        self.assertEqual(music.find_youtube_videos(context, "коты"), [("a" * 11, 'Кот "a"'), ("b" * 11, 'Кот "b"')])
        conversation = ConversationMemory(8, str.strip)
        runner = ComputerActionRunner(SimpleNamespace(get_tool=lambda name: music), str(self.folder), conversation=conversation)
        with patch("alfred.browser_window.webbrowser.open") as opened, \
                patch("alfred.browser_window._Accessibility", side_effect=OSError("no browser")):
            for name in "ab":
                runner._timed_execute(context, "open_youtube_video", {"query": "коты"})
                self.assertEqual(opened.call_args.args[0], "https://www.youtube.com/watch?v=" + name * 11)
            with self.assertRaisesRegex(RuntimeError, "already opened"):
                runner._timed_execute(context, "open_youtube_video", {"query": "коты"})
            page = ""
            with self.assertRaisesRegex(RuntimeError, "No YouTube"):
                runner._execute(context, "open_youtube_video", {"query": "ничего"})


class MaintenanceTests(SkillCase):
    def test_skills_are_generalized_while_idle(self):
        self.store.learn("Громкость 30", VOLUME_STEPS)
        upkeep = MemoryMaintenance(ConversationMemory(8, str.strip), None, answering(VOLUME_TEMPLATE), str.strip,
                                   quiet_seconds=0, skills=self.store)
        ready = threading.Event()
        generalize = self.store.generalize_next
        self.store.generalize_next = lambda chat: (generalize(chat), ready.set())
        upkeep.start()
        self.assertTrue(ready.wait(3))
        upkeep.drain(1)
        self.assertEqual(self.store.list_skills()[0]["inputs"], ["громкость в процентах"])


if __name__ == "__main__":
    unittest.main()
