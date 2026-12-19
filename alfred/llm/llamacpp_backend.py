"""llama.cpp backend: a supervised local ``llama-server`` with MTP speculative decoding."""

from __future__ import annotations

import base64
import http.client
import json
import mimetypes
import os
import socket
import subprocess
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path

from alfred.llm.base import LLMUnavailable, StreamChunk, cancellable, collect_stream


@dataclass(frozen=True)
class LlamaCppConfig:
    server_exe: str
    model_path: str
    mmproj_path: str = ""
    draft_path: str = ""
    alias: str = "alfred-gemma4-12b"
    host: str = "127.0.0.1"
    port: int = 45772
    ctx_size: int = 16384
    gpu_layers: str = "auto"
    flash_attention: str = "on"
    kv_cache_type: str = "q8_0"
    draft_depth: int = 3
    fit_margin_mb: int = 768
    # Copying prompt states to RAM delays a request that replaces another one; a full prefill is cheaper.
    cache_ram_mb: int = 0
    start_timeout: float = 180.0
    log_path: str = ""

    def missing_files(self) -> list[str]:
        required = [self.server_exe, self.model_path, *(path for path in (self.mmproj_path, self.draft_path) if path)]
        return [path or "<not configured>" for path in required if not path or not Path(path).is_file()]


def build_server_command(config: LlamaCppConfig) -> list[str]:
    command = [
        config.server_exe, "--model", config.model_path, "--alias", config.alias,
        "--host", config.host, "--port", str(config.port),
        # The default allows every origin, which would let any open web page use the model.
        "--cors-origins", "localhost", "--no-ui",
        "--ctx-size", str(config.ctx_size), "--parallel", "1",
        # With "auto", --fit places as many layers as free memory allows instead of failing.
        "--gpu-layers", config.gpu_layers, "--fit", "on", "--fit-target", str(config.fit_margin_mb),
        "--flash-attn", config.flash_attention,
        "--cache-type-k", config.kv_cache_type, "--cache-type-v", config.kv_cache_type,
        "--cache-ram", str(config.cache_ram_mb),
        "--jinja", "--reasoning-format", "deepseek",
    ]
    if config.mmproj_path:
        command += ["--mmproj", config.mmproj_path]
    if config.draft_path:
        command += ["--spec-draft-model", config.draft_path, "--spec-type", "draft-mtp",
                    "--spec-draft-n-max", str(config.draft_depth)]
    return command


def convert_messages(messages: list[dict]) -> list[dict]:
    """Convert Ollama messages to the OpenAI shape.

    Gemma chat templates may require alternating roles that start with the user,
    so neighbouring messages of one role are joined.
    """
    converted: list[dict] = []
    for message in messages:
        role, text = message["role"], str(message.get("content") or "")
        images = [_image_part(image) for image in message.get("images") or []]
        if role == "assistant" and not any(item["role"] == "user" for item in converted):
            continue
        if converted and converted[-1]["role"] == role:
            previous = converted[-1]
            previous["text"] = "\n\n".join(part for part in (previous["text"], text) if part)
            previous["images"].extend(images)
        else:
            converted.append({"role": role, "text": text, "images": images})
    return [
        {"role": item["role"],
         "content": [*item["images"], {"type": "text", "text": item["text"]}] if item["images"] else item["text"]}
        for item in converted
    ]


def _image_part(image) -> dict:
    if isinstance(image, (bytes, bytearray)):
        data, mime = bytes(image), "image/png"
    else:
        data = Path(image).read_bytes()
        mime = mimetypes.guess_type(str(image))[0] or "image/png"
    encoded = base64.b64encode(data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}


def _stats(timings: dict | None) -> dict:
    timings = timings or {}
    prefill = int(float(timings.get("prompt_ms") or 0) * 1_000_000)
    decode = int(float(timings.get("predicted_ms") or 0) * 1_000_000)
    return {
        "total_duration": prefill + decode, "load_duration": 0,
        "prompt_eval_count": timings.get("prompt_n") or 0, "prompt_eval_duration": prefill,
        "eval_count": timings.get("predicted_n") or 0, "eval_duration": decode,
        "draft_count": timings.get("draft_n") or 0,
        "draft_accepted_count": timings.get("draft_n_accepted") or 0,
    }


class LlamaCppBackend:
    name = "llama.cpp"

    def __init__(self, config: LlamaCppConfig):
        self.config = config
        self.model = config.alias
        self.mtp_active = False
        self._process: subprocess.Popen | None = None
        self._job = None
        self._log = None
        self._lock = threading.RLock()

    # Process supervision -------------------------------------------------

    def start(self) -> None:
        with self._lock:
            if self._alive():
                return
            missing = self.config.missing_files()
            if missing:
                raise LLMUnavailable("llama.cpp files are missing, run setup_models.bat: " + ", ".join(missing))
            try:
                self._launch(self.config)
                self.mtp_active = bool(self.config.draft_path)
            except LLMUnavailable as exc:
                if not self.config.draft_path:
                    raise
                print(f"[LLM] llama.cpp did not start with MTP: {exc}. Retrying without it.")
                self._launch(replace(self.config, draft_path=""))
                self.mtp_active = False

    def _launch(self, config: LlamaCppConfig) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.3)
            if probe.connect_ex((config.host, config.port)) == 0:
                raise LLMUnavailable(f"port {config.port} is already in use; set ALFRED_LLAMACPP_PORT")
        if config.log_path:
            Path(config.log_path).parent.mkdir(parents=True, exist_ok=True)
        self._log = open(config.log_path or os.devnull, "w", encoding="utf-8", errors="replace")
        try:
            self._process = subprocess.Popen(
                build_server_command(config), stdin=subprocess.DEVNULL, stdout=self._log,
                stderr=subprocess.STDOUT, cwd=str(Path(config.server_exe).parent),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            self._stop()
            raise LLMUnavailable(f"could not run {config.server_exe}: {exc}") from exc
        self._job = _kill_with_parent(self._process)
        deadline = time.monotonic() + config.start_timeout
        while time.monotonic() < deadline:
            code = self._process.poll()
            if code is not None:
                self._stop()
                raise LLMUnavailable(f"llama-server exited with code {code}. {_last_lines(config.log_path)}")
            if self._healthy():
                return
            time.sleep(0.2)
        self._stop()
        raise LLMUnavailable(f"llama-server was not ready after {config.start_timeout:.0f}s; see {config.log_path}")

    def _alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def _healthy(self) -> bool:
        connection = http.client.HTTPConnection(self.config.host, self.config.port, timeout=2)
        try:
            connection.request("GET", "/health")
            return connection.getresponse().status == 200
        except (OSError, http.client.HTTPException):
            return False
        finally:
            connection.close()

    def _stop(self) -> None:
        process, self._process = self._process, None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        if self._log is not None:
            self._log.close()
            self._log = None
        _close_job(self._job)
        self._job = None

    def release(self) -> None:
        with self._lock:
            self._stop()

    def restore(self) -> None:
        self.start()

    def close(self) -> None:
        self.release()

    # Requests --------------------------------------------------------------

    def payload(self, messages, *, think, json_mode, max_tokens, stream) -> dict:
        payload = {
            "model": self.model, "messages": convert_messages(messages), "stream": stream, "cache_prompt": True,
            # Sampling recommended by the author of this Gemma build.
            "temperature": 0.6, "top_k": 64, "top_p": 0.9, "min_p": 0.05, "repeat_penalty": 1.1,
            # None keeps what Ollama does for this model by default: reason first.
            "chat_template_kwargs": {"enable_thinking": True if think is None else bool(think)},
        }
        if json_mode:
            payload.update(temperature=0, seed=42, repeat_penalty=1.0, response_format={"type": "json_object"})
        if max_tokens:
            payload["max_tokens"] = max_tokens
        return payload

    def _open(self, payload: dict, on_socket=None) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        with self._lock:
            if not self._alive():
                print("[LLM] llama-server is not running; starting it.")
                self.start()
        connection = http.client.HTTPConnection(self.config.host, self.config.port, timeout=600)
        try:
            connection.request("POST", "/v1/chat/completions", json.dumps(payload).encode("utf-8"),
                               {"Content-Type": "application/json"})
            if on_socket is not None:
                on_socket(connection.sock)  # available before the prompt is processed
            response = connection.getresponse()
        except (OSError, http.client.HTTPException) as exc:
            connection.close()
            raise LLMUnavailable(f"llama-server request failed: {exc}") from exc
        if response.status != 200:
            detail = response.read(4000).decode("utf-8", errors="replace")
            response.close()
            connection.close()
            # A rejected request, such as one that exceeds the context, is not an outage.
            raise RuntimeError(f"llama-server rejected the request ({response.status}): {detail[:600]}")
        return connection, response

    def chat(self, messages, *, think=None, json_mode=False, max_tokens=None, cancel=None) -> dict:
        if cancel is not None:
            return collect_stream(self._stream(messages, think, json_mode, max_tokens, cancel))
        connection, response = self._open(self.payload(
            messages, think=think, json_mode=json_mode, max_tokens=max_tokens, stream=False))
        try:
            data = json.loads(response.read())
        except (OSError, http.client.HTTPException) as exc:
            raise LLMUnavailable(f"llama-server closed the connection: {exc}") from exc
        finally:
            response.close()
            connection.close()
        message = data["choices"][0]["message"]
        return {"message": {"role": "assistant", "content": message.get("content") or "",
                            "thinking": message.get("reasoning_content") or ""}, **_stats(data.get("timings"))}

    def stream(self, messages, *, think=None, cancel=None):
        return self._stream(messages, think, False, None, cancel)

    def _stream(self, messages, think, json_mode, max_tokens, cancel):
        payload = self.payload(messages, think=think, json_mode=json_mode, max_tokens=max_tokens, stream=True)
        sockets: list[socket.socket] = []

        def abort():
            # Closing the connection makes llama-server stop the generation at once.
            for sock in sockets:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

        try:
            for event in cancellable(lambda: _read_events(*self._open(payload, sockets.append)), cancel, abort):
                if event.get("error"):
                    raise RuntimeError(f"llama-server error: {event['error']}")
                delta = (event.get("choices") or [{}])[0].get("delta") or {}
                stats = _stats(event["timings"]) if event.get("timings") else None
                if delta.get("content") or delta.get("reasoning_content") or stats:
                    yield StreamChunk(delta.get("content") or "", delta.get("reasoning_content") or "", stats)
        except (OSError, http.client.HTTPException) as exc:
            raise LLMUnavailable(f"llama-server stream failed: {exc}") from exc


def _read_events(connection, response):
    try:
        for raw in response:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            yield json.loads(data)
        raise http.client.IncompleteRead(b"")
    finally:
        response.close()
        connection.close()


def _last_lines(path: str, count: int = 6) -> str:
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return " | ".join(line.strip() for line in lines[-count:] if line.strip())


def _kill_with_parent(process: subprocess.Popen):
    """Tie the server to Alfred with a Windows job, so a crash cannot leave it holding GPU memory."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class BasicLimits(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BasicLimits), ("IoInfo", ctypes.c_uint64 * 6),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = kernel32.CreateJobObjectW(None, None)
    limits = ExtendedLimits()
    limits.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if (not job or not kernel32.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
            or not kernel32.AssignProcessToJobObject(job, int(process._handle))):
        print("[LLM] Could not tie llama-server to Alfred's lifetime; it may outlive a crash.")
        _close_job(job)
        return None
    return job


def _close_job(job) -> None:
    if job and os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(job))
