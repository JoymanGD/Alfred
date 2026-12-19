import io
import queue
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from alfred.audio import AudioEngine
from alfred.input import LocalInputServer, QueueInputSink
from alfred.llm.base import GenerationCancelled, StreamChunk
from alfred.speech import ReasoningFilter, ReplyStream, SpeechSegmenter
from alfred.streaming_reply import stream_reply
from alfred.turns import Turn


def segments_of(text, size=3):
    segmenter, result = SpeechSegmenter(), []
    for start in range(0, len(text), size):
        result += segmenter.feed(text[start:start + size])
    return result + segmenter.flush()


class SegmenterTests(unittest.TestCase):
    def test_nothing_is_lost_or_reordered(self):
        text = "Привет, рад тебя слышать. Сегодня 19.12, курс 3.14, и т. е. всё хорошо! Что дальше? " * 4
        self.assertEqual(" ".join(segments_of(text)).split(), text.split())

    def test_first_segment_is_available_before_the_second_sentence_ends(self):
        self.assertEqual(SpeechSegmenter().feed("Конечно, сейчас расскажу. Дело в том"), ["Конечно, сейчас расскажу."])

    def test_long_opening_sentence_is_cut_at_a_clause(self):
        segments = SpeechSegmenter().feed("Если говорить совсем простыми словами, то свет рассеивается в воздухе ")
        self.assertEqual(segments, ["Если говорить совсем простыми словами,"])

    def test_abbreviations_initials_and_decimals_do_not_end_a_sentence(self):
        for text in ("Это написал А. С. Пушкин в деревне", "Цена выросла на 3.5 процента за год", "Ask Dr. Smith about it tomorrow"):
            with self.subTest(text=text):
                self.assertEqual(SpeechSegmenter().feed(text), [])

    def test_number_ends_a_sentence_but_not_a_list_marker(self):
        self.assertEqual(SpeechSegmenter().feed("Сейчас около 20. Завтра теплее"), ["Сейчас около 20."])
        self.assertEqual(SpeechSegmenter(first_min=1).feed("1. Открой браузер"), [])

    def test_text_without_punctuation_is_still_limited(self):
        self.assertTrue(all(len(segment) <= 260 for segment in segments_of("слово " * 300)))


class ReasoningFilterTests(unittest.TestCase):
    def test_reasoning_split_across_chunks_never_becomes_visible(self):
        reasoning = ReasoningFilter()
        text = "".join(reasoning.feed(part) for part in ("<thi", "nk>secret", " plan</th", "ink>Hello", " <b")) + reasoning.flush()
        self.assertEqual(text, "Hello <b")

    def test_unclosed_reasoning_is_dropped(self):
        reasoning = ReasoningFilter()
        self.assertEqual(reasoning.feed("<think>still thinking") + reasoning.flush(), "")


class ReplyStreamTests(unittest.TestCase):
    def test_producer_waits_for_speech(self):
        stream, pushed = ReplyStream(max_ahead=2), []

        def produce():
            for index in range(5):
                stream.push(str(index))
                pushed.append(index)
            stream.finish()

        thread = threading.Thread(target=produce, daemon=True)
        thread.start()
        time.sleep(0.15)
        self.assertEqual(pushed, [0, 1])
        self.assertEqual(list(stream.segments(consume=True)), ["0", "1", "2", "3", "4"])
        thread.join(1)

    def test_cancel_releases_a_waiting_producer(self):
        stream = ReplyStream(max_ahead=1)
        stream.push("a")
        result = []
        thread = threading.Thread(target=lambda: result.append(stream.push("b")), daemon=True)
        thread.start()
        stream.cancel()
        thread.join(1)
        self.assertEqual(result, [False])


def script(*texts, gate=None, gate_after=None):
    def open_stream(messages, cancel=None):
        for index, text in enumerate(texts):
            if gate is not None and index == gate_after:
                gate.wait(5)
            if cancel is not None and cancel.is_set():
                raise GenerationCancelled()
            yield StreamChunk(text)
    return open_stream


class StreamReplyTests(unittest.TestCase):
    def test_reply_is_published_before_generation_ends(self):
        gate, events, outcome = threading.Event(), queue.Queue(), []
        open_stream = script("Первое предложение готово. ", "Второе ещё пишется.", gate=gate, gate_after=1)
        thread = threading.Thread(target=lambda: outcome.append(
            stream_reply(open_stream, [], events, turn=Turn(), language="ru")), daemon=True)
        thread.start()
        reply = events.get(timeout=2)
        self.assertEqual(next(reply.segments()), "Первое предложение готово.")
        self.assertEqual(outcome, [])
        gate.set()
        thread.join(2)
        self.assertEqual(outcome[0].text, "Первое предложение готово. Второе ещё пишется.")
        self.assertTrue(outcome[0].spoken)

    def test_rejected_draft_is_never_spoken(self):
        events = queue.Queue()
        outcome = stream_reply(script("I am not sure about that. ", "More text."), [], events, turn=None,
                               language="en", judge=lambda draft: "search")
        self.assertEqual((outcome.verdict, outcome.spoken), ("search", False))
        self.assertTrue(events.empty())

    def test_structured_output_is_not_read_aloud(self):
        events = queue.Queue()
        for text in ('{"action": "open_browser", "args": {}}. ', "```json\n{}\n```"):
            outcome = stream_reply(script(text), [], events, turn=None, language="en")
            self.assertFalse(outcome.spoken)
        self.assertTrue(events.empty())

    def test_cancelled_turn_stops_the_reply(self):
        turn, events = Turn(), queue.Queue()

        def open_stream(messages, cancel=None):
            yield StreamChunk("This is the first sentence. ")
            turn.cancel.set()
            raise GenerationCancelled()

        outcome = stream_reply(open_stream, [], events, turn=turn, language="en")
        self.assertTrue(outcome.cancelled)
        self.assertEqual(outcome.text, "This is the first sentence.")

    def test_failure_after_speech_started_keeps_what_was_said(self):
        def open_stream(messages, cancel=None):
            yield StreamChunk("This part was already spoken. And")
            raise RuntimeError("connection lost")

        outcome = stream_reply(open_stream, [], queue.Queue(), turn=None, language="en")
        self.assertTrue(outcome.spoken)

        def broken(messages, cancel=None):
            raise RuntimeError("no model")
            yield

        with self.assertRaisesRegex(RuntimeError, "no model"):
            stream_reply(broken, [], queue.Queue(), turn=None, language="en")


class FakeOutput:
    opened = []

    def __init__(self, **kwargs):
        self.written, self.aborted = [], False
        FakeOutput.opened.append(self)

    def start(self): pass
    def stop(self): pass
    def close(self): pass
    def abort(self): self.aborted = True

    def write(self, block):
        self.written.append(float(block[0, 0]))
        time.sleep(0.002)


class FakeTTS:
    def __init__(self):
        self.texts = []

    def synthesize(self, text, language):
        self.texts.append(text)
        return np.full(8192, 0.1 * len(self.texts), dtype=np.float32), 16000


class PlaybackTests(unittest.TestCase):
    def setUp(self):
        FakeOutput.opened = []
        self.tts = FakeTTS()
        self.engine = AudioEngine(self.tts, lambda text: "en")
        for target in ("alfred.audio.boost_current_process_session_volume", "alfred.audio.sd.OutputStream"):
            patcher = patch(target, FakeOutput if target.endswith("OutputStream") else lambda: False)
            patcher.start()
            self.addCleanup(patcher.stop)

    def play(self, stream, interrupt, started):
        result = []
        thread = threading.Thread(target=lambda: result.append(
            self.engine.play_reply_stream(stream, interrupt, threading.Event(), started.set)), daemon=True)
        thread.start()
        return thread, result

    def test_audio_starts_while_the_reply_is_still_being_generated(self):
        stream, started = ReplyStream(language="en"), threading.Event()
        stream.push("First sentence.")
        thread, result = self.play(stream, threading.Event(), started)
        self.assertTrue(started.wait(2), "speech waited for the complete reply")
        stream.push("Second sentence.")
        stream.finish()
        thread.join(3)
        self.assertEqual(result, [True])
        self.assertEqual(self.tts.texts, ["First sentence.", "Second sentence."])
        self.assertEqual(len(FakeOutput.opened), 1)

    def test_interruption_discards_prepared_audio(self):
        stream, started, interrupt = ReplyStream(language="en"), threading.Event(), threading.Event()
        for index in range(6):
            stream.push(f"Sentence number {index}.")
        thread, result = self.play(stream, interrupt, started)
        started.wait(2)
        interrupt.set()
        thread.join(2)
        self.assertEqual(result, [False])
        self.assertTrue(FakeOutput.opened[0].aborted)
        self.assertTrue(stream.cancelled)
        self.assertLess(len(self.tts.texts), 6)

    def test_failed_segment_does_not_silence_the_rest(self):
        def synthesize(text, language):
            if "bad" in text:
                raise RuntimeError("synthesis failed")
            return np.full(4096, 0.2, dtype=np.float32), 16000

        self.tts.synthesize = synthesize
        stream = ReplyStream(language="en")
        for text in ("A good one.", "A bad one.", "Another good one."):
            stream.push(text)
        stream.finish()
        thread, result = self.play(stream, threading.Event(), threading.Event())
        thread.join(3)
        self.assertEqual(result, [True])
        self.assertNotIn("bad", self.engine.recent_speech().split("A good one.")[0])


class TurnTests(unittest.TestCase):
    def test_new_request_cancels_the_previous_reply(self):
        requests, interrupted = queue.Queue(), threading.Event()
        sink = QueueInputSink(requests, interrupted)
        sink.submit_text("first")
        sink.submit_text("second")
        first, second = requests.get(), requests.get()
        self.assertEqual((first, second), ("first", "second"))
        self.assertTrue(first.turn.cancel.is_set())
        self.assertFalse(second.turn.cancel.is_set())
        self.assertTrue(interrupted.is_set())

    def test_partial_speech_never_becomes_a_request(self):
        requests, activity, gate_calls = queue.Queue(), [], []
        ready = threading.Event()
        ready.set()
        gate = SimpleNamespace(accepts=lambda *args, **kwargs: gate_calls.append(args) or True)
        server = LocalInputServer(requests, threading.Event(), port=0, ready_event=ready, voice_address_gate=gate,
                                  on_voice_activity=lambda: activity.append(1))
        lines = ['{"type": "register", "role": "voice"}', '{"type": "voice_partial", "text": "delete everything"}']
        server._client_loop(_Client(lines), ("127.0.0.1", 1))
        self.assertEqual(activity, [1])
        self.assertEqual(gate_calls, [])
        self.assertTrue(requests.empty())


class _Client:
    def __init__(self, lines):
        self.lines = lines

    def makefile(self, *args, **kwargs):
        return io.StringIO("\n".join(self.lines))

    def sendall(self, data): pass
    def close(self): pass


if __name__ == "__main__":
    unittest.main()
