import queue
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from alfred.asr import ASRConfig, StableTranscript, create_asr_backend, sounds_finished
from alfred.listen import mic_listener, transcribe_audio


class BackendSelectionTests(unittest.TestCase):
    def test_only_one_model_is_loaded(self):
        loaded = []
        loaders = {name: lambda chosen, config: loaded.append(chosen) or chosen for name in ("gigaam-v4", "whisper")}
        self.assertEqual(create_asr_backend(ASRConfig(), loaders), "gigaam-v4")
        self.assertEqual(loaded, ["gigaam-v4"])

    def test_missing_model_falls_back_to_whisper(self):
        def missing(name, config):
            raise FileNotFoundError("not downloaded")

        loaders = {"gigaam-v4": missing, "whisper": lambda name, config: name}
        self.assertEqual(create_asr_backend(ASRConfig(), loaders), "whisper")
        with self.assertRaisesRegex(RuntimeError, "No speech recognition"):
            create_asr_backend(ASRConfig(fallbacks=()), loaders)

    def test_unknown_backend_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "ALFRED_ASR_BACKEND"):
            create_asr_backend(ASRConfig(backend="cloud"))

    def test_both_interfaces_are_supported(self):
        self.assertEqual(transcribe_audio(SimpleNamespace(transcribe_text=lambda audio: "new"), np.zeros(1)), "new")
        old = SimpleNamespace(transcribe=lambda audio, **kwargs: ([SimpleNamespace(text=kwargs["hotwords"])], None))
        self.assertEqual(transcribe_audio(old, np.zeros(1), ["a", "b"]), "a,b")


class TranscriptTests(unittest.TestCase):
    def test_only_repeated_words_are_stable(self):
        transcript = StableTranscript()
        self.assertEqual(transcript.update("Открой бра"), "")
        self.assertEqual(transcript.update("открой браузер и"), "открой")
        self.assertEqual(transcript.update("Открой браузер, и найди"), "Открой браузер, и")

    def test_open_phrases_wait_for_the_full_pause(self):
        for text in ("Открой браузер.", "What time is it?"):
            self.assertTrue(sounds_finished(text), text)
        for text in ("", "Открой браузер и", "Открой браузер и.", "Ну...", "Найди,", "I want to."):
            self.assertFalse(sounds_finished(text), text)


SPEECH, SILENCE = 1.0, 0.0


class ListenerTests(unittest.TestCase):
    def listen(self, levels, texts, **options):
        """Run the listener over a scripted microphone until it submits an utterance."""
        position = SimpleNamespace(value=0)

        class Stream:
            def __init__(self, **kwargs):
                self.levels = iter(levels)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, block_size):
                position.value += 1
                # Recognition is instant here, so give its thread a moment.
                threading.Event().wait(0.005)
                return np.full((block_size, 1), next(self.levels), dtype=np.float32), False

        class Sink:
            is_ready = True
            partials = []

            def submit_voice_partial(self, text):
                self.partials.append(text)

            def submit_voice_candidate(self, text, **context):
                self.received, self.at_block = text, position.value
                raise SystemExit

        heard = []

        def transcribe(audio):
            heard.append(len(audio))
            return texts(audio)

        sink = Sink()
        sink.partials = []
        with patch("alfred.listen.sd.InputStream", Stream), self.assertRaises(SystemExit):
            mic_listener(
                sink, lambda: lambda pcm, rate: SimpleNamespace(item=lambda: float(pcm.mean())),
                lambda: SimpleNamespace(transcribe_text=transcribe), 0.01, 0.64, 0.032, 8.0,
                threading.Event(), queue.Queue(), queue.Queue(), [], str.strip, **options,
            )
        return sink, heard

    def test_finished_sentence_ends_the_turn_early_with_one_recognition(self):
        sink, heard = self.listen([SPEECH] * 10 + [SILENCE] * 40, lambda audio: "Открой браузер.",
                                  fast_end_silence_seconds=0.32)
        self.assertEqual(sink.received, "Открой браузер.")
        self.assertLess(sink.at_block, 10 + 20)
        self.assertEqual(len(heard), 1)

    def test_unfinished_sentence_gets_the_full_pause(self):
        sink, heard = self.listen([SPEECH] * 10 + [SILENCE] * 40, lambda audio: "Открой браузер и",
                                  fast_end_silence_seconds=0.32)
        self.assertEqual(sink.at_block, 10 + 20)
        self.assertEqual(len(heard), 1)

    def test_resumed_speech_discards_the_early_text(self):
        levels = [SPEECH] * 5 + [SILENCE] * 7 + [SPEECH] * 10 + [SILENCE] * 40

        def texts(audio):
            return "Удали файл, нет, не удаляй." if len(audio) > 20 * 512 else "Удали файл."

        sink, heard = self.listen(levels, texts, fast_end_silence_seconds=0.32)
        self.assertEqual(sink.received, "Удали файл, нет, не удаляй.")
        self.assertEqual(len(heard), 2)

    def test_partial_text_is_only_a_hint(self):
        sink, _ = self.listen([SPEECH] * 40 + [SILENCE] * 40, lambda audio: "Удали всё.",
                              partial_interval_seconds=0.16)
        self.assertTrue(sink.partials)
        self.assertEqual(sink.received, "Удали всё.")
        self.assertGreater(sink.at_block, 40)


if __name__ == "__main__":
    unittest.main()
