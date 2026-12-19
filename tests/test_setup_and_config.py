import hashlib
import importlib.util
import io
import os
import queue
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from alfred import model_files
from alfred.agent import _reply_live
from alfred.config import LLM_PLACEHOLDER, load_config
from alfred.decider import IntentDecider
from alfred.llm.base import StreamChunk
from alfred.model_files import PinnedFile
from alfred.startup import preload_components
from alfred.tts import OmniVoiceTTSBackend, TTSConfig
from scripts import benchmark, configure_vane, setup_models

ROOT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
    def load(self, **environment):
        kept = {key: value for key, value in os.environ.items() if not key.startswith("ALFRED_")}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {**kept, **environment}, clear=True):
            return load_config(directory)

    def test_defaults(self):
        config = self.load()
        self.assertEqual(config.llm_backend, "auto")
        self.assertIn("Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced", config.ollama_model)
        self.assertEqual(config.decider_gguf_file, "decider-4b-v3-Q4_K_M.gguf")
        self.assertEqual(config.vane_embedding_model, "qwen3-embedding:0.6b")
        self.assertEqual((config.asr_backend, config.image_backend), ("gigaam-v4", "auto"))
        self.assertFalse(config.chat_thinking)
        self.assertIn(LLM_PLACEHOLDER, config.system_prompt)

    def test_environment_overrides(self):
        config = self.load(ALFRED_LLM_BACKEND="Ollama", ALFRED_MTP="0", ALFRED_MTP_DRAFT_DEPTH="5")
        self.assertEqual((config.llm_backend, config.mtp_enabled, config.mtp_draft_depth), ("ollama", False, 5))

    def test_weights_of_ollama_are_reused(self):
        file = PinnedFile("model.gguf", "", "ab" * 32)
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"OLLAMA_MODELS": directory}):
            self.assertTrue(model_files.locate(file, directory).endswith("model.gguf"))
            blob = model_files.ollama_blob(file.sha256)
            blob.parent.mkdir()
            blob.touch()
            self.assertEqual(model_files.locate(file, directory), str(blob))


class DeciderTests(unittest.TestCase):
    def model(self, probability):
        return SimpleNamespace(system_one=lambda *args, **kwargs: {
            "answers": {"decision": {"choice": "approve", "x_p_max": probability}}})

    def test_settings_cannot_weaken_confirmations(self):
        decider = IntentDecider("m", "f", sensitive_probability=0.1)
        decider._model = self.model(0.79)
        with self.assertRaisesRegex(ValueError, "Low confidence"):
            decider.choose({}, "?", {"approve": "", "reject": ""}, sensitive_choices={"approve"})
        decider._model = self.model(0.81)
        self.assertEqual(decider.choose({}, "?", {"approve": ""}, sensitive_choices={"approve"}), "approve")

    def test_installed_version_is_used_until_the_new_one_is_downloaded(self):
        with tempfile.TemporaryDirectory() as cache:
            snapshot = Path(cache) / "models--Mapika--decider-4b-GGUF" / "snapshots" / "old"
            snapshot.mkdir(parents=True)
            for name in ("decider-4b-v2.1-Q4_K_M.gguf", "tokenizer.json", "decider_config.json"):
                (snapshot / name).touch()
            decider = IntentDecider("Mapika/decider-4b-GGUF", "decider-4b-v3-Q4_K_M.gguf",
                                    fallback_gguf_file="decider-4b-v2.1-Q4_K_M.gguf")
            with patch("huggingface_hub.constants.HF_HUB_CACHE", cache), patch("decider.infer.Decider") as constructor:
                decider._get_model()
        self.assertEqual(constructor.call_args.args[0], str(snapshot))
        self.assertEqual(constructor.call_args.kwargs["gguf_file"], "decider-4b-v2.1-Q4_K_M.gguf")


class AgentReplyTests(unittest.TestCase):
    def run_reply(self, verdicts, *texts):
        events, memory, searches = queue.Queue(), [], []
        chat = SimpleNamespace(stream=lambda messages, cancel=None: iter([StreamChunk(text) for text in texts]))
        context = SimpleNamespace(user_text="who is X?", language="en", recent_history=[], analyze_vision=None,
                                  decider=SimpleNamespace(choose=lambda *args, **kwargs: verdicts.pop(0)))
        conversation = SimpleNamespace(append=lambda role, text: memory.append(text))
        with patch("alfred.agent._follow_verdict", lambda *args: searches.append(args[2]) or "Found online."):
            _reply_live(chat, [], events, conversation, str.strip, None, "en", context, None)
        return [events.get() for _ in range(events.qsize())], memory, searches

    def test_unsure_answer_is_replaced_before_anything_is_said(self):
        spoken, memory, searches = self.run_reply(["search"], "I do not know who that is. ", "Sorry.")
        self.assertEqual((spoken, memory, searches), (["Found online."], ["Found online."], ["who is X?"]))

    def test_doubt_that_appears_later_adds_a_checked_answer(self):
        spoken, memory, _ = self.run_reply(["reply", "search"], "X is a known person. ", "But I am not sure.")
        self.assertEqual(spoken[0].text, "X is a known person. But I am not sure.")
        self.assertEqual((spoken[1], len(memory)), ("Found online.", 2))


class VoiceTests(unittest.TestCase):
    def test_saved_voice_is_reused_until_its_definition_changes(self):
        created = []

        class Prompt:
            def save(self, path):
                Path(path).write_text("voice")

        class Model:
            sampling_rate = 24000

            def __init__(self):
                self.steps = []

            def generate(self, **kwargs):
                self.steps.append(kwargs["num_step"])
                return [[0.0, 0.1]]

            def create_voice_clone_prompt(self, **kwargs):
                created.append(kwargs["ref_text"])
                return Prompt()

        with (tempfile.TemporaryDirectory() as directory,
              patch("alfred.tts.VoiceClonePrompt", SimpleNamespace(load=lambda path: "loaded"))):
            def backend(instruct):
                tts = OmniVoiceTTSBackend(TTSConfig("cpu", voice_instruct=instruct, num_step=8, voice_cache_dir=directory))
                tts._model = Model()
                tts.synthesize("Hello", "en")
                return tts

            backend("male")
            second = backend("male")
            self.assertEqual((len(created), second._voice_clone_prompt, second._model.steps), (1, "loaded", [8]))
            backend("female")
            self.assertEqual(len(created), 2)
            third = OmniVoiceTTSBackend(TTSConfig("cpu", voice_instruct="male", num_step=8, voice_cache_dir=directory))
            third._model = Model()
            third.warmup()
            self.assertEqual(third._model.steps, [8], "the first real reply must not pay for the warm-up")


class StartupTests(unittest.TestCase):
    def test_language_model_loads_after_the_models_of_fixed_size(self):
        order = []

        def step(name):
            return lambda: order.append(name)

        preload_components(SimpleNamespace(warmup=step("decider")), SimpleNamespace(start=step("llm")),
                           SimpleNamespace(warmup_tts=step("tts")), SimpleNamespace(warmup=step("ocr")))
        self.assertEqual(order, ["decider", "tts", "llm", "ocr"])


class Response(io.BytesIO):
    def __init__(self, data, status=200):
        super().__init__(data)
        self.status, self.headers = status, {"Content-Length": str(len(data))}


class DownloadTests(unittest.TestCase):
    data = b"model weights"

    def file(self, sha256=None):
        return PinnedFile("m.gguf", "https://example.com/m.gguf", sha256 or hashlib.sha256(self.data).hexdigest())

    def test_interrupted_download_continues(self):
        with tempfile.TemporaryDirectory() as directory:
            folder, ranges = Path(directory), []
            (folder / "m.gguf.part").write_bytes(self.data[:5])

            def opener(request, timeout):
                ranges.append(request.get_header("Range"))
                return Response(self.data[5:], 206)

            path = setup_models.download(self.file(), folder, opener)
            self.assertEqual((path.read_bytes(), ranges), (self.data, ["bytes=5-"]))

    def test_changed_file_is_not_installed(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "corrupted"):
                setup_models.download(self.file("00" * 32), Path(directory), lambda *a, **k: Response(self.data))
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_archive_cannot_write_outside_its_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "a.zip"
            with zipfile.ZipFile(archive, "w") as bundle:
                bundle.writestr("../evil.dll", "x")
            with self.assertRaisesRegex(RuntimeError, "Unsafe path"):
                setup_models.extract_server([archive], Path(directory) / "installed" / "server")

    def test_libraries_end_up_next_to_the_server(self):
        with tempfile.TemporaryDirectory() as directory:
            root, archives = Path(directory), []
            for name, member in (("server", "build/bin/llama-server.exe"), ("cuda", "cudart64.dll")):
                archives.append(root / f"{name}.zip")
                with zipfile.ZipFile(archives[-1], "w") as bundle:
                    bundle.writestr(member, "x")
            target = root / "installed" / "server"
            setup_models.extract_server(archives, target)
            self.assertEqual({path.name for path in target.iterdir()}, {"llama-server.exe", "cudart64.dll"})


class VaneSetupTests(unittest.TestCase):
    def test_provider_is_added_once(self):
        providers, url = [], "http://127.0.0.1:45772"

        def fetch(address, method="GET", payload=None, timeout=None):
            if method == "POST":
                providers.append(payload)
            return {"values": {"modelProviders": providers}}

        self.assertTrue(configure_vane.register("http://127.0.0.1:3000", url, fetch))
        self.assertFalse(configure_vane.register("http://127.0.0.1:3000", url, fetch))
        self.assertEqual(len(providers), 1)


class BenchmarkTests(unittest.TestCase):
    def test_statistics(self):
        result = benchmark.summary([float(value) for value in range(1, 101)])
        self.assertEqual((result["median"], result["p95"], result["n"]), (50.5, 95.0, 100))
        self.assertEqual(benchmark.summary([]), {"n": 0})

    def test_word_error_rate(self):
        self.assertEqual(benchmark.word_error_rate("Всё готово, сэр.", "все готово сэр"), 0)
        self.assertAlmostEqual(benchmark.word_error_rate("open the browser now", "open browser now please"), 0.5)

    def test_comparison_shows_the_change(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for index, value in enumerate((2.0, 1.0)):
                paths.append(Path(directory) / f"{index}.json")
                paths[-1].write_text(
                    '{"benchmark": "llm", "results": {"run%d": {"first": {"median": %s, "p95": 3, "n": 5}}}}'
                    % (index, value))
            lines = benchmark.compare(*paths)
        self.assertIn("first/median", lines[1])
        self.assertIn("-50.0%", lines[1])

    def test_every_command_has_a_parser(self):
        parser = benchmark.build_parser()
        for command in benchmark.BENCHMARKS:
            self.assertEqual(parser.parse_args([command]).command, command)


class WakeWordTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("knock", ROOT / "knock_listener" / "alfred_knock_listener.py")
        self.knock = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.knock)
        self.log = []
        self.knock.write_log = self.log.append

    def hear(self, scores, heard=None):
        """Feed one block per score. Returns the started count and the audio that Whisper received."""
        knock, started, checked, resets = self.knock, [], [], []
        remaining = iter(scores)

        class Stream:
            reads = 0

            def __init__(self, **kwargs): pass
            def __enter__(self): return self
            def __exit__(self, *args): return False

            def read(self, size):
                Stream.reads += 1
                if Stream.reads > len(scores):
                    raise EOFError
                return np.full((size, 1), Stream.reads, dtype=np.int16), False

        def transcribe(model, audio):
            checked.append(audio)
            return heard, [heard]

        model = SimpleNamespace(predict=lambda pcm: {"alfred": next(remaining)}, reset=lambda: resets.append(1))
        with (patch.object(knock.sd, "InputStream", Stream), patch.object(knock, "transcribe_audio", transcribe),
              patch.object(knock, "start_alfred_if_needed", lambda: started.append(1)),
              self.assertRaises(EOFError)):
            knock.wakeword_loop(model, object() if heard is not None else None)
        self.assertEqual(len(resets), max(len(checked), len(started)))
        return len(started), checked

    def test_hybrid_starts_alfred_only_for_the_whole_phrase(self):
        scores = [0.0] * 60 + [0.9] + [0.0] * 10
        started, checked = self.hear(scores, "Тук-тук, Альфред")
        self.assertEqual((started, len(checked)), (1, 1))
        self.assertEqual(self.hear(scores, "Альфред Хичкок снял этот фильм")[0], 0)

    def test_whisper_gets_the_words_before_and_after_the_detection(self):
        _, checked = self.hear([0.0] * 60 + [0.9] + [0.0] * 10, "Тук-тук, Альфред")
        blocks = np.round(checked[0][::1280] * 32768).astype(int).tolist()
        self.assertEqual(blocks, list(range(25, 67)))
        self.assertEqual(checked[0].dtype, np.float32)

    def test_whisper_rests_until_the_name_is_heard(self):
        self.assertEqual(self.hear([0.1] * 50, "Тук-тук, Альфред"), (0, []))

    def test_detector_alone_needs_no_whisper(self):
        started, checked = self.hear([0.0] * 5 + [0.9] + [0.9] * 5)
        self.assertEqual((started, checked), (1, []))

    def test_missing_detector_falls_back_to_whisper(self):
        knock = self.knock
        self.assertIsNone(knock.load_wakeword_model())
        with (tempfile.TemporaryDirectory() as directory, patch.object(knock, "KNOCK_BACKEND", "hybrid"),
              patch.object(knock, "WAKEWORD_FOLDER", Path(directory))):
            self.assertIsNone(knock.load_wakeword_model())
        self.assertIn("setup_models.bat --only wakeword", self.log[0])

    def test_default_phrases_are_recognized(self):
        knock = self.knock
        for phrase in ("Knock knock, Alfred!", "Тук-тук, Альфред"):
            self.assertTrue(knock.is_knock_phrase(phrase), phrase)


if __name__ == "__main__":
    unittest.main()
