import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from alfred.llm.base import ChatFunction, GenerationCancelled, LLMUnavailable, StreamChunk
from alfred.llm.factory import FallbackBackend, create_llm_backend
from alfred.llm.llamacpp_backend import LlamaCppBackend, LlamaCppConfig, build_server_command, convert_messages
from alfred.llm.ollama_backend import OllamaBackend

TIMINGS = {"prompt_n": 12, "prompt_ms": 20.0, "predicted_n": 2, "predicted_ms": 40.0, "draft_n": 4, "draft_n_accepted": 3}


class FakeServer:
    """Speaks the part of the llama-server protocol that Alfred uses."""

    def __init__(self, words=("Hello", " there"), endless=False, status=200, truncated=False):
        self.requests, self.disconnected = [], threading.Event()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.requests.append(body)
                self.send_response(status)
                self.end_headers()
                if status != 200:
                    self.wfile.write(b'{"error": "context exceeded"}')
                elif not body["stream"]:
                    self.wfile.write(json.dumps({
                        "choices": [{"message": {"content": "Hello there", "reasoning_content": "hm"}}],
                        "timings": TIMINGS}).encode())
                else:
                    self.stream()

            def event(self, payload):
                self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
                self.wfile.flush()

            def stream(self):
                try:
                    self.event({"choices": [{"delta": {"reasoning_content": "thinking"}}]})
                    while True:
                        for word in words:
                            self.event({"choices": [{"delta": {"content": word}}]})
                        if not endless:
                            break
                        time.sleep(0.01)
                    if truncated:
                        return
                    self.event({"choices": [], "timings": TIMINGS})
                    self.wfile.write(b"data: [DONE]\n\n")
                except OSError:
                    owner.disconnected.set()

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def backend(self):
        backend = LlamaCppBackend(LlamaCppConfig("server", "model", port=self.http.server_port))
        backend._alive = lambda: True
        return backend

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.http.shutdown()
        self.http.server_close()


class LlamaCppProtocolTests(unittest.TestCase):
    def test_stream_separates_reasoning_from_text_and_reports_statistics(self):
        with FakeServer() as server:
            chunks = list(server.backend().stream([{"role": "user", "content": "hi"}], think=False))
        self.assertEqual("".join(chunk.text for chunk in chunks), "Hello there")
        self.assertEqual("".join(chunk.reasoning for chunk in chunks), "thinking")
        self.assertEqual(chunks[-1].stats["eval_count"], 2)
        self.assertEqual(chunks[-1].stats["draft_accepted_count"], 3)
        self.assertFalse(server.requests[0]["chat_template_kwargs"]["enable_thinking"])

    def test_structured_request_asks_for_deterministic_json(self):
        with FakeServer() as server:
            reply = ChatFunction(server.backend()).structured([{"role": "user", "content": "hi"}])
        self.assertEqual(reply["message"]["content"], "Hello there")
        self.assertEqual(server.requests[0]["response_format"], {"type": "json_object"})
        self.assertEqual(server.requests[0]["temperature"], 0)

    def test_cancelling_stops_the_consumer_and_the_server(self):
        with FakeServer(endless=True) as server:
            cancel = threading.Event()
            stream = server.backend().stream([{"role": "user", "content": "hi"}], cancel=cancel)
            next(stream)
            cancel.set()
            started = time.monotonic()
            with self.assertRaises(GenerationCancelled):
                for _ in stream:
                    pass
            self.assertLess(time.monotonic() - started, 1)
            self.assertTrue(server.disconnected.wait(3), "the server kept generating")

    def test_lost_connection_counts_as_unavailable(self):
        with FakeServer(truncated=True) as server, self.assertRaises(LLMUnavailable):
            list(server.backend().stream([{"role": "user", "content": "hi"}]))

    def test_rejected_request_is_not_an_outage(self):
        with FakeServer(status=400) as server, self.assertRaises(RuntimeError) as caught:
            server.backend().chat([{"role": "user", "content": "hi"}])
        self.assertNotIsInstance(caught.exception, LLMUnavailable)
        self.assertIn("context exceeded", str(caught.exception))


class MessageConversionTests(unittest.TestCase):
    def test_roles_alternate_and_start_with_the_user(self):
        converted = convert_messages([
            {"role": "system", "content": "s"}, {"role": "assistant", "content": "lost start"},
            {"role": "user", "content": "a"}, {"role": "user", "content": "b"}, {"role": "assistant", "content": "c"},
        ])
        self.assertEqual([item["role"] for item in converted], ["system", "user", "assistant"])
        self.assertEqual(converted[1]["content"], "a\n\nb")

    def test_image_is_sent_inline(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.jpg"
            path.write_bytes(b"jpeg")
            content = convert_messages([{"role": "user", "content": "what?", "images": [str(path)]}])[0]["content"]
        self.assertTrue(content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(content[1], {"type": "text", "text": "what?"})


class ServerCommandTests(unittest.TestCase):
    def test_server_is_local_and_uses_mtp_with_flash_attention(self):
        command = build_server_command(LlamaCppConfig("s.exe", "m.gguf", "p.gguf", "d.gguf", draft_depth=2))
        pairs = dict(zip(command, command[1:]))
        self.assertEqual(pairs["--host"], "127.0.0.1")
        self.assertEqual(pairs["--cors-origins"], "localhost")
        self.assertEqual(pairs["--flash-attn"], "on")
        self.assertEqual(pairs["--cache-ram"], "0")
        self.assertEqual(pairs["--spec-type"], "draft-mtp")
        self.assertEqual(pairs["--spec-draft-n-max"], "2")
        self.assertEqual(pairs["--mmproj"], "p.gguf")

    def test_no_draft_model_means_no_speculative_decoding(self):
        self.assertNotIn("--spec-type", build_server_command(LlamaCppConfig("s.exe", "m.gguf")))

    def test_missing_files_are_reported_with_the_fix(self):
        with self.assertRaisesRegex(LLMUnavailable, "setup_models.bat"):
            LlamaCppBackend(LlamaCppConfig("none.exe", "none.gguf")).start()

    def test_start_retries_without_mtp(self):
        with tempfile.TemporaryDirectory() as directory:
            files = [Path(directory) / name for name in ("s.exe", "m.gguf", "d.gguf")]
            for file in files:
                file.touch()
            backend = LlamaCppBackend(LlamaCppConfig(str(files[0]), str(files[1]), draft_path=str(files[2])))
            launched = []

            def launch(config):
                launched.append(config.draft_path)
                if config.draft_path:
                    raise LLMUnavailable("unknown argument")

            with patch.object(backend, "_launch", launch):
                backend.start()
        self.assertEqual(launched, [str(files[2]), ""])
        self.assertFalse(backend.mtp_active)


class FakeBackend:
    def __init__(self, name, *, start_error=None, stream=()):
        self.name = self.model = name
        self.start_error, self.script, self.closed, self.calls = start_error, stream, False, 0

    def start(self):
        if self.start_error:
            raise self.start_error

    def chat(self, messages, **kwargs):
        self.calls += 1
        if self.script and isinstance(self.script[0], Exception):
            raise self.script[0]
        return {"message": {"content": self.name}}

    def stream(self, messages, **kwargs):
        for item in self.script:
            if isinstance(item, Exception):
                raise item
            yield StreamChunk(item)

    def close(self):
        self.closed = True


class FallbackTests(unittest.TestCase):
    def test_failed_start_switches_and_reports_the_active_model(self):
        first, second = FakeBackend("llama", start_error=LLMUnavailable("no files")), FakeBackend("ollama")
        ready = []
        backend = FallbackBackend(first, second, on_ready=lambda item: ready.append(item.model))
        backend.start()
        self.assertEqual((backend.model, ready), ("ollama", ["ollama"]))
        self.assertTrue(first.closed)

    def test_outage_during_chat_is_answered_by_the_fallback(self):
        backend = FallbackBackend(FakeBackend("llama", stream=[LLMUnavailable("down")]), FakeBackend("ollama"))
        self.assertEqual(backend.chat([])["message"]["content"], "ollama")

    def test_stream_is_repeated_only_if_nothing_was_produced(self):
        silent = FallbackBackend(FakeBackend("a", stream=[LLMUnavailable("down")]), FakeBackend("b", stream=["ok"]))
        self.assertEqual([chunk.text for chunk in silent.stream([])], ["ok"])
        started = FallbackBackend(FakeBackend("a", stream=["half", LLMUnavailable("down")]), FakeBackend("b", stream=["ok"]))
        received = []
        with self.assertRaises(LLMUnavailable):
            for chunk in started.stream([]):
                received.append(chunk.text)
        self.assertEqual(received, ["half"])

    def test_last_backend_failure_is_raised(self):
        with self.assertRaises(LLMUnavailable):
            FallbackBackend(FakeBackend("only", start_error=LLMUnavailable("down"))).start()

    def test_unknown_backend_name_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "ALFRED_LLM_BACKEND"):
            create_llm_backend(SimpleNamespace(llm_backend="cloud"), None)


class OllamaBackendTests(unittest.TestCase):
    def test_stream_and_json_options(self):
        calls = []

        def chat(**kwargs):
            calls.append(kwargs)
            if kwargs.get("stream"):
                return iter([{"message": {"content": "Hi"}}, {"message": {"content": "!"}, "done": True, "eval_count": 2}])
            return {"message": {"content": "{}"}}

        backend = OllamaBackend("m", options={"num_ctx": 4096}, client=SimpleNamespace(chat=chat))
        chunks = list(backend.stream([], think=False))
        self.assertEqual("".join(chunk.text for chunk in chunks), "Hi!")
        self.assertEqual(chunks[-1].stats["eval_count"], 2)
        ChatFunction(backend).structured([])
        self.assertEqual(calls[1]["format"], "json")
        self.assertEqual(calls[1]["options"], {"num_ctx": 4096, "temperature": 0, "seed": 42})

    def test_unreachable_server_is_an_outage(self):
        def chat(**kwargs):
            raise ConnectionError("refused")

        with self.assertRaises(LLMUnavailable):
            OllamaBackend("m", client=SimpleNamespace(chat=chat)).chat([])


if __name__ == "__main__":
    unittest.main()
