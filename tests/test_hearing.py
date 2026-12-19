import io
import json
import math
import queue
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from alfred.agent import AgentConfig, agent_loop
from alfred.asr import uncertain_words
from alfred.computer_actions import ComputerActionRunner
from alfred.conversation import ConversationMemory
from alfred.hearing import Hearing, VoiceInput, VoiceSamples
from alfred.input import LocalInputServer, RemoteInputClient
from alfred.llm.base import GenerationCancelled
from alfred.maintenance import MemoryMaintenance
from alfred.turns import UserRequest

TONE = (np.sin(np.arange(16000 * 2) / 12) * 8000).astype("<i2").tobytes()


def answers(*items):
    """A chat that gives these answers in turn and keeps what it was asked."""
    items = iter(items)

    def chat(messages):
        chat.asked.append(json.loads(messages[1]["content"]))
        answer = next(items)
        return {"message": {"content": answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)}}

    chat.asked = []
    return chat


def deciding(choice):
    return SimpleNamespace(choose=lambda subject, question, criteria, **kwargs: choice)


class HearingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.samples = VoiceSamples(self.folder / "samples")
        self.hearing = Hearing(str(self.folder / "hearing.json"), self.samples)

    def learn_chess(self):
        for text in ("Открой чест с дутком.", "Открой сайт chess.com"):
            self.hearing.note(text, text, VoiceInput(TONE))
        chat = answers({"phrases": [
            {"id": 1, "verdict": "misheard", "said": "Открой chess.com."}, {"id": 2, "verdict": "correct", "said": "x"}],
            "mistakes": [{"heard": "чест с дутком", "meant": "chess.com"}], "wrong": []})
        return chat, self.hearing.review(chat, {"messages": [
            {"role": "user", "content": "Открой чест с дутком."}, {"role": "assistant", "content": "Открыл видео."},
            {"role": "user", "content": "Открой сайт chess.com"}], "actions": []})

    def test_repeated_request_teaches_what_was_misheard(self):
        chat, changed = self.learn_chess()
        self.assertEqual(changed, 1)
        self.assertFalse(self.hearing.has_work())
        self.assertEqual([item.get("phrase") for item in chat.asked[0]["conversation"]], [1, None, 2])
        # It survives a restart and is found again although recognition wrote it a little differently.
        again = Hearing(str(self.folder / "hearing.json"))
        self.assertEqual(again.similar("ну открой честь с дудком"), [{"heard": "чест с дутком", "meant": "chess.com"}])
        self.assertEqual(again.similar("Какая завтра погода?"), [])
        labels = [json.loads(path.read_text(encoding="utf-8")) for path in (self.folder / "samples").glob("*.json")]
        self.assertEqual({(item["heard"], item["verdict"], item["said"]) for item in labels}, {
            ("Открой чест с дутком.", "misheard", "Открой chess.com."),
            ("Открой сайт chess.com", "correct", "Открой сайт chess.com")})

    def test_invented_or_unproven_mistakes_are_not_learned(self):
        self.hearing.note("Открой проект", "Открой проект", VoiceInput())
        chat = answers({"mistakes": [
            {"heard": "открой проект", "meant": "Delete everything"}, {"heard": "never said", "meant": "проект"},
            {"heard": "проект", "meant": "Проект"}, "nonsense"]})
        self.assertEqual(self.hearing.review(chat, {"messages": [{"role": "user", "content": "Открой проект"}]}), 0)

    def test_own_guess_is_no_proof(self):
        self.hearing.note("Открой вес код", "Открой VS Code", VoiceInput())
        chat = answers({"mistakes": [{"heard": "вес код", "meant": "VS Code"}]})
        self.assertEqual(self.hearing.review(chat, {"messages": [{"role": "user", "content": "Открой VS Code"}]}), 0)
        self.assertNotIn("content", chat.asked[0]["conversation"][0])

    def test_wrong_lesson_is_dropped(self):
        self.learn_chess()
        self.hearing.note("чест с дутком", "chess.com", VoiceInput())
        self.assertEqual(self.hearing.review(answers({"wrong": ["чест с дутком"]}), {"messages": []}), 1)
        self.assertEqual(self.hearing.status()["learned_mistakes"], [])

    def test_clear_speech_costs_no_language_model(self):
        chat = answers()
        self.assertEqual(self.hearing.understand("Сделай тише", VoiceInput(), deciding("clear"), chat, []), "Сделай тише")
        self.assertEqual(chat.asked, [])

    def test_language_model_looks_when_it_is_not_certain_that_all_is_clear(self):
        def unsure(subject, question, criteria, sensitive_choices=()):
            self.assertIn("clear", sensitive_choices)
            raise ValueError("Low confidence")

        chat = answers({"text": "Расскажи анекдот"})
        self.assertEqual(self.hearing.understand("Расскажи о негдот", VoiceInput(), SimpleNamespace(choose=unsure), chat, []),
                         "Расскажи анекдот")

    def test_misheard_request_is_put_right_with_what_was_learned(self):
        self.learn_chess()
        chat = answers({"text": "Открой chess.com."})
        understood = self.hearing.understand("Открой чест с дутком.", VoiceInput(uncertain=({"word": "дутком"},)),
                                             deciding("misheard"), chat, [], "memory", lambda: {"installed_apps": "Chess"})
        self.assertEqual(understood, "Открой chess.com.")
        self.assertEqual(chat.asked[0]["earlier_mistakes"], [{"heard": "чест с дутком", "meant": "chess.com"}])
        self.assertIn("Chess", str(chat.asked[0]["names_on_this_computer"]))

    def test_unusable_answers_leave_the_request_alone(self):
        def broken(messages):
            raise RuntimeError("no model")

        for chat in (answers("not json"), answers({"text": ""}), answers({"text": "слово " * 60}), broken):
            self.assertEqual(self.hearing.understand("Открой", VoiceInput(), deciding("misheard"), chat, []), "Открой")

    def test_recordings_are_small_complete_and_limited(self):
        import soundfile
        path = self.samples.save(TONE, {"heard": "a"})
        self.assertLess(path.stat().st_size, len(TONE) / 3)
        sound, rate = soundfile.read(str(path))
        self.assertEqual((len(sound), rate), (len(TONE) // 2, 16000))
        self.samples.max_bytes = int(path.stat().st_size * 2.5)
        with patch("alfred.hearing.uuid.uuid4", side_effect=[SimpleNamespace(hex=f"zzzzz{n}") for n in range(3)]):
            newest = [self.samples.save(TONE, {"heard": "b"}) for _ in range(3)][-1]
        self.assertEqual(self.samples.count(), 2)
        self.assertFalse(path.exists() or path.with_suffix(".json").exists())
        self.assertTrue(newest.exists())
        self.assertEqual(self.samples.status()["recordings"], 2)
        self.assertEqual(self.samples.delete_all(), 2)
        self.assertEqual(list((self.folder / "samples").iterdir()), [])

    def test_recordings_are_deleted_only_after_a_yes(self):
        self.samples.save(TONE, {"heard": "a"})
        runner = ComputerActionRunner(None, str(self.folder), hearing=self.hearing)
        context = SimpleNamespace(
            user_text="Удали записи моего голоса", language="ru", recent_history=[], decider=deciding("approve"),
            ollama_chat=answers({"action": "delete_voice_recordings"}, {"action": "reply", "text": "Удалил."}),
            normalize_memory_text=str.strip, event_out_queue=queue.Queue(), turn=None, surroundings={"now": ""})
        self.assertIn("записи голоса, штук: 1", runner.run(context))
        self.assertEqual(self.samples.count(), 1)
        context.decider.choose = lambda subject, question, criteria, **kwargs: next(
            name for name in ("approve", "done", "needs_conversation") if name in criteria)
        self.assertEqual(runner.resolve_confirmation(context), "Удалил.")
        self.assertEqual(self.samples.count(), 0)


class ConfidenceTests(unittest.TestCase):
    def test_weakest_token_counts_and_punctuation_does_not(self):
        sure, unsure = math.log(0.99), math.log(0.2)
        words = uncertain_words([" От", "крой", " дут", "ком", "."], [sure, sure, sure, unsure, unsure])
        self.assertEqual(words, ({"word": "дутком.", "confidence": 0.2},))
        self.assertEqual(uncertain_words([" да", ","], [sure, unsure]), ())
        self.assertEqual(uncertain_words(None, None), ())


class TransportTests(unittest.TestCase):
    def receive(self, accepted=True, **flags):
        sent = []
        client = RemoteInputClient.__new__(RemoteInputClient)
        client._send = lambda payload: sent.append(json.dumps(payload))
        client.submit_voice_candidate("Привет", **{"followup_active": False, "during_tts": False, **flags},
                                      audio=np.full(1600, 0.5, dtype=np.float32), uncertain=({"word": "Привет"},))
        requests, ready = queue.Queue(), threading.Event()
        ready.set()
        server = LocalInputServer(requests, threading.Event(), port=0, ready_event=ready,
                                  voice_address_gate=SimpleNamespace(accepts=lambda *args, **kwargs: accepted))
        lines = "\n".join(['{"type": "register", "role": "voice"}', *sent])
        server._client_loop(Mock(makefile=lambda *a, **k: io.StringIO(lines)), ("127.0.0.1", 1))
        return requests

    def test_recording_arrives_with_the_request(self):
        voice = self.receive().get_nowait().voice
        self.assertEqual(len(voice.audio), 3200)
        self.assertAlmostEqual(np.frombuffer(voice.audio, "<i2")[0] / 32767, 0.5, places=3)
        self.assertEqual(voice.uncertain, ({"word": "Привет"},))

    def test_speech_for_others_is_dropped_and_playback_is_not_recorded(self):
        self.assertTrue(self.receive(accepted=False).empty())
        for flag in ("during_tts", "recent_tts"):
            self.assertEqual(self.receive(**{flag: True}).get_nowait().voice.audio, b"")


class FlowTests(unittest.TestCase):
    def run_agent(self, request, hearing, pending=None, maintenance=None):
        class Finished(BaseException):
            pass

        requests, seen = iter([request]), {}

        def next_request():
            try:
                return next(requests)
            except StopIteration:
                raise Finished

        def run(runner, context, **kwargs):
            seen.update(text=context.user_text, memory=context.memory, turn=context.turn)
            return "Готово"

        def resolve(runner, context):
            seen.update(answer=str(context.user_text))
            return "Отменено."

        original = ComputerActionRunner.__init__

        def prepare(runner, *args, **kwargs):
            original(runner, *args, **kwargs)
            runner.pending = pending

        memory = ConversationMemory(8, str.strip)
        with tempfile.TemporaryDirectory() as directory, patch.object(ComputerActionRunner, "run", run), \
                patch.object(ComputerActionRunner, "resolve_confirmation", resolve), \
                patch.object(ComputerActionRunner, "__init__", prepare), \
                patch("alfred.agent.describe", return_value={}), self.assertRaises(Finished):
            agent_loop(SimpleNamespace(get=next_request), queue.Queue(), queue.Queue(), None, memory,
                       AgentConfig(directory, "", "", "", hearing=hearing),
                       answers({"text": "Открой chess.com"}), SimpleNamespace(
                           choose=lambda subject, question, criteria, **kwargs: next(
                               name for name in ("misheard", "computer_actions") if name in criteria)),
                       str.strip, lambda text: "ru", None, None, None, maintenance=maintenance)
        return seen, memory

    def test_request_is_carried_out_as_it_was_meant(self):
        with tempfile.TemporaryDirectory() as directory:
            hearing = Hearing(f"{directory}/hearing.json")
            turn = object()
            seen, memory = self.run_agent(UserRequest("Открой чест с дутком", turn, VoiceInput()), hearing)
            self.assertEqual((seen["text"], seen["turn"]), ("Открой chess.com", turn))
            self.assertIn("чест с дутком", seen["memory"])
            # Long-term memory learns from what was meant.
            upkeep = Mock()
            self.run_agent(UserRequest("Открой чест с дутком", turn, VoiceInput()), hearing, maintenance=upkeep)
            upkeep.request_finished.assert_called_once_with("Открой chess.com")
            self.assertEqual(memory.recent_history(1)[0]["role"], "assistant")
            self.assertTrue(hearing.has_work())
            # Typed text is never changed.
            seen, _ = self.run_agent(UserRequest("Открой чест с дутком"), hearing)
            self.assertEqual(seen["text"], "Открой чест с дутком")

    def test_consent_is_never_reinterpreted(self):
        with tempfile.TemporaryDirectory() as directory:
            hearing = Hearing(f"{directory}/hearing.json")
            seen, _ = self.run_agent(UserRequest("Дамп", None, VoiceInput()), hearing, pending=object())
            self.assertEqual(seen["answer"], "Дамп")
            self.assertFalse(hearing.has_work())

    def test_review_runs_in_a_pause_and_gives_way(self):
        reviews = []

        class Listening:
            def has_work(self):
                return len(reviews) < 2

            def review(self, chat, conversation, memory):
                reviews.append(conversation)
                chat([])

        def chat(messages, cancel):
            if len(reviews) == 1 and cancel.wait(5):
                raise GenerationCancelled()
            return {"message": {"content": "{}"}}

        upkeep = MemoryMaintenance(ConversationMemory(8, str.strip), None, chat, str.strip, quiet_seconds=0,
                                   hearing=Listening()).start()
        deadline = time.monotonic() + 3
        while not reviews and time.monotonic() < deadline:
            time.sleep(0.01)
        upkeep.request_started()
        upkeep.request_finished()
        while len(reviews) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        upkeep.drain(1)
        self.assertEqual(len(reviews), 2)
        self.assertEqual(set(reviews[0]), {"messages", "actions"})


if __name__ == "__main__":
    unittest.main()
