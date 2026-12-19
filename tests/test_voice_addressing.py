import queue
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from alfred.addressing import VoiceAddressGate, _resembles_recent_reply
from alfred.decider import IntentDecider
from alfred.input import LocalInputServer
from alfred.listen import mic_listener


class Memory:
    def recent_history(self, limit):
        return [
            {"role": "user", "content": "How are you?"},
            {"role": "assistant", "content": "Good. How can I help?"},
        ][-limit:]


class QuestionMemory:
    def recent_history(self, limit):
        return [
            {"role": "user", "content": "Weather for tomorrow?"},
            {"role": "assistant", "content": "For which city should I check the weather?"},
        ][-limit:]


class Decider:
    def __init__(self, *choices):
        self.choices = iter(choices)
        self.calls = []

    def choose(self, subject, question, criteria):
        self.calls.append((subject, question, criteria))
        choice = next(self.choices)
        assert choice in criteria, (choice, criteria)
        return choice


class VoiceAddressingTests(unittest.TestCase):
    def test_microphone_forwards_complete_utterance_without_wake_word(self):
        class Stream:
            def __init__(self, **kwargs):
                self.blocks = iter([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, block_size):
                return np.full((block_size, 1), next(self.blocks), dtype=np.float32), False

        class Sink:
            is_ready = True

            def submit_voice_candidate(self, text, **context):
                self.received = (text, context)
                raise SystemExit

        sink = Sink()
        asr = SimpleNamespace(transcribe=lambda audio, **kwargs: ([SimpleNamespace(text="Open browser")], None))
        with patch("alfred.listen.sd.InputStream", Stream):
            with self.assertRaises(SystemExit):
                mic_listener(
                    sink, lambda: lambda pcm, rate: SimpleNamespace(item=lambda: float(pcm.mean())),
                    lambda: asr, 0.01, 0.05, 0.01, 8.0,
                    threading.Event(), queue.Queue(), queue.Queue(), [], str.strip,
                )
        self.assertEqual(sink.received[0], "Open browser")
        self.assertFalse(sink.received[1]["followup_active"])

    def test_followup_window_is_measured_at_speech_start(self):
        clock = SimpleNamespace(now=0.0)

        class Stream:
            def __init__(self, **kwargs):
                self.blocks = iter([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, block_size):
                clock.now += 0.02
                return np.full((block_size, 1), next(self.blocks), dtype=np.float32), False

        class Sink:
            is_ready = True

            def submit_voice_candidate(self, text, **context):
                self.context = context
                raise SystemExit

        sink = Sink()
        asr = SimpleNamespace(transcribe=lambda audio, **kwargs: ([SimpleNamespace(text="Tallinn")], None))
        followups = queue.Queue()
        followups.put("assistant_replied")
        with (patch("alfred.listen.sd.InputStream", Stream),
              patch("alfred.listen.time.monotonic", lambda: clock.now)):
            with self.assertRaises(SystemExit):
                mic_listener(
                    sink, lambda: lambda pcm, rate: SimpleNamespace(item=lambda: float(pcm.mean())),
                    lambda: asr, 0.01, 0.05, 0.01, 0.05,
                    threading.Event(), followups, queue.Queue(), [], str.strip,
                )
        self.assertGreater(clock.now, 0.05)
        self.assertTrue(sink.context["followup_active"])

    def test_decider_uses_complete_cached_snapshot_when_remote_revision_changes(self):
        with tempfile.TemporaryDirectory() as cache:
            snapshot = Path(cache) / "models--Mapika--decider-4b-GGUF" / "snapshots" / "older-revision"
            snapshot.mkdir(parents=True)
            (snapshot / "decider-4b-v2.1-Q4_K_M.gguf").touch()
            (snapshot / "tokenizer.json").write_text("{}", encoding="utf-8")
            with (patch("huggingface_hub.constants.HF_HUB_CACHE", cache),
                  patch("decider.infer.Decider") as constructor):
                IntentDecider("Mapika/decider-4b-GGUF", "decider-4b-v2.1-Q4_K_M.gguf")._get_model()
            self.assertEqual(constructor.call_args.args[0], str(snapshot))

    def test_available_request_without_name_reaches_core(self):
        decider = Decider("assistant", "complete", "operation", "available", "computer")
        incoming = queue.Queue()
        interrupted = threading.Event()
        server = LocalInputServer(incoming, interrupted, voice_address_gate=VoiceAddressGate(decider, Memory()))
        self.assertTrue(server._handle_voice_candidate({
            "text": "Open browser", "followup_active": False, "during_tts": False,
        }))
        self.assertEqual(incoming.get_nowait(), "Open browser")
        self.assertTrue(interrupted.is_set())
        self.assertEqual(decider.calls[0][0]["recent_conversation"], [])
        self.assertIn("available_capabilities", decider.calls[3][0])

    def test_background_speech_does_not_interrupt_audio(self):
        decider = Decider("new_speech", "media")
        incoming = queue.Queue()
        interrupted = threading.Event()
        server = LocalInputServer(incoming, interrupted, voice_address_gate=VoiceAddressGate(decider, Memory()))
        self.assertFalse(server._handle_voice_candidate({
            "text": "And now the next move", "followup_active": True, "during_tts": True,
        }))
        self.assertTrue(incoming.empty())
        self.assertFalse(interrupted.is_set())
        self.assertTrue(decider.calls[1][0]["continuation_window_active"])

    def test_assistant_audio_echo_is_ignored(self):
        gate = VoiceAddressGate(Decider("echo"), Memory())
        self.assertFalse(gate.accepts("Good. How can I help?", followup_active=True, during_tts=True))

    def test_short_reply_after_audio_is_not_echo(self):
        gate = VoiceAddressGate(Decider("new_speech", "assistant", "unrelated", "complete", "dialogue"), Memory())
        self.assertTrue(gate.accepts("Thanks", followup_active=True, during_tts=False, recent_tts=True))

    def test_shared_word_with_assistant_question_is_not_an_echo(self):
        self.assertFalse(_resembles_recent_reply(
            "For Tallinn", "For which city should I check the weather?",
        ))
        self.assertTrue(_resembles_recent_reply(
            "For which city", "For which city should I check the weather?",
        ))

    def test_short_answer_to_assistant_question_survives_echo_and_source_checks(self):
        gate = VoiceAddressGate(Decider("echo", "self_talk", "answer"), QuestionMemory())
        self.assertTrue(gate.accepts(
            "For Tallinn", followup_active=True, during_tts=False, recent_tts=True,
        ))

    def test_question_at_the_end_of_a_long_reply_is_seen(self):
        reply = "Подробности. " * 80 + "Подтвердите действие: открыть проект. Выполнить?"
        memory = SimpleNamespace(recent_history=lambda limit: [{"role": "assistant", "content": reply}])
        decider = Decider("assistant", "answer")
        self.assertTrue(VoiceAddressGate(decider, memory).accepts("Да.", followup_active=True, during_tts=False))
        for subject, _, _ in decider.calls:
            self.assertIn("Выполнить?", str(subject))

    def test_other_person_and_self_talk_are_ignored(self):
        for source, utterance in (("other_person", "Masha, open browser"),
                                  ("self_talk", "I should open browser")):
            with self.subTest(source=source):
                gate = VoiceAddressGate(Decider(source), Memory())
                self.assertFalse(gate.accepts(utterance, followup_active=False, during_tts=False))

    def test_greetings_are_handled_as_dialogue_without_a_special_case(self):
        for utterance in ("Hello!", "Alfred, hello!"):
            with self.subTest(utterance=utterance):
                gate = VoiceAddressGate(Decider("unclear", "complete", "dialogue"), Memory())
                self.assertTrue(gate.accepts(utterance, followup_active=False, during_tts=False))

    def test_fragment_is_ignored_even_during_followup_window(self):
        gate = VoiceAddressGate(Decider("assistant", "unrelated", "fragment", "unrelated", "not_named"), Memory())
        self.assertFalse(gate.accepts("Home", followup_active=True, during_tts=False))

    def test_fragment_outside_a_conversation_counts_only_with_the_name(self):
        for named, heard in (("named", True), ("not_named", False)):
            gate = VoiceAddressGate(Decider("assistant", "fragment", named, "dialogue"), Memory())
            self.assertEqual(gate.accepts("Альфред, отмени работу", followup_active=False, during_tts=False), heard)

    def test_fragment_that_names_alfred_is_heard(self):
        gate = VoiceAddressGate(Decider(
            "assistant", "unrelated", "fragment", "unrelated", "named", "operation", "available", "computer",
        ), Memory())
        self.assertTrue(gate.accepts("And Alfred open a video", followup_active=True, during_tts=False))

    def test_context_resolves_a_real_followup(self):
        gate = VoiceAddressGate(Decider("unclear", "unrelated", "fragment", "related", "dialogue"), Memory())
        self.assertTrue(gate.accepts("And tomorrow?", followup_active=True, during_tts=False))

    def test_short_question_uses_only_the_latest_exchange(self):
        decider = Decider("assistant", "unrelated", "fragment", "related", "dialogue")
        gate = VoiceAddressGate(decider, Memory())
        self.assertTrue(gate.accepts("Why?", followup_active=True, during_tts=False))
        self.assertEqual(len(decider.calls[3][0]["recent_conversation"]), 2)

    def test_unavailable_operation_needs_explicit_address(self):
        for address, expected in (("not_named", False), ("named", True)):
            with self.subTest(address=address):
                gate = VoiceAddressGate(
                    Decider("assistant", "complete", "operation", "unavailable", address), Memory()
                )
                self.assertEqual(gate.accepts(
                    "Turn on the room light", followup_active=False, during_tts=False,
                ), expected)

    def test_external_interface_overrules_optimistic_capability_decision(self):
        gate = VoiceAddressGate(
            Decider("assistant", "complete", "operation", "available", "external", "not_named"),
            Memory(),
        )
        self.assertFalse(gate.accepts("Bring me a cup", followup_active=False, during_tts=False))

    def test_question_about_unavailable_action_remains_dialogue(self):
        gate = VoiceAddressGate(Decider("unclear", "complete", "dialogue"), Memory())
        self.assertTrue(gate.accepts("How can I turn on the light?", followup_active=False, during_tts=False))


if __name__ == "__main__":
    unittest.main()
