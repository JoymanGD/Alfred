import os
import queue
import threading
import uuid
import re
import ctypes
import time
from collections import deque
from contextlib import nullcontext

import numpy as np

import sounddevice as sd
from comtypes import CLSCTX_ALL, COMMETHOD, GUID, HRESULT, CoCreateInstance, IUnknown
from ctypes import POINTER

from alfred.speech import ReplyStream
from alfred.tooling import AssistantOutput


def clean_text_for_tts(text: str) -> str:
    text = text.replace("\r", " ").replace("\n", " ")
    text = re.sub(r"\[[^\]]*\]\([^)]+\)", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[*_`#~|]+", " ", text)
    text = re.sub(r'["“”\'‘’«»„]+', " ", text)
    text = re.sub(r"[ \t]+([,.!?;:])", r"\1", text)
    text = re.sub(r"([,.!?;:]){2,}", r"\1", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class AudioEngine:
    def __init__(self, tts_backend, detect_language, tts_gain: float = 1.0, resources=None, prefetch: int = 2):
        self.tts_backend = tts_backend
        self.detect_language = detect_language
        self.tts_gain = max(0.1, float(tts_gain))
        self._session_volume_boost_logged = False
        self._warmup_done = False
        self.resources = resources
        self.prefetch = max(1, prefetch)
        self._recent_speech: deque[tuple[float, str]] = deque(maxlen=4)

    def warmup_tts(self):
        if self._warmup_done:
            return
        warmup = getattr(self.tts_backend, "warmup", None)
        if callable(warmup):
            warmup()
        self._warmup_done = True

    def synthesize_audio(self, text: str, reply_language: str | None = None, gain_state: dict | None = None):
        spoken_text = clean_text_for_tts(text)
        language = self.detect_language(text or spoken_text)
        if reply_language and len(re.findall(r"\w+", spoken_text)) < 6:
            language = reply_language  # too short to detect; keep the accent of the whole reply
        if not spoken_text:
            spoken_text = (
                "Извини, я не смог сформировать ответ."
                if language == "ru"
                else "Sorry, I couldn't form a reply."
            )
        if re.search(r"[\u0400-\u04FF]", spoken_text) and language not in {"ru", "uk"}:
            language = "ru"
        with self.resources.using("tts") if self.resources is not None else nullcontext():
            audio, sample_rate = self.tts_backend.synthesize(spoken_text, language)
        boosted_audio = self._apply_tts_gain(audio, gain_state)
        return boosted_audio, sample_rate

    def recent_speech(self, window_seconds: float = 20.0) -> str:
        """Text of the segments the microphone may be hearing back right now."""
        oldest = time.monotonic() - window_seconds
        return " ".join(text for started, text in list(self._recent_speech) if started >= oldest)

    def play_reply_stream(self, stream: ReplyStream, interrupt_event, playing_event, on_started=None) -> bool:
        """Play segments in order while the following ones are being synthesized.

        Returns False if playback was interrupted. Clips live in a queue owned by
        this call, so audio of an abandoned reply can never reach a later one.
        """
        clips: queue.Queue = queue.Queue(maxsize=self.prefetch)

        def stopped() -> bool:
            if interrupt_event.is_set():
                stream.cancel()
            return stream.cancelled

        def put(clip) -> bool:
            while not stream.cancelled:
                try:
                    clips.put(clip, timeout=0.05)
                    return True
                except queue.Full:
                    continue
            return False

        def synthesize() -> None:
            gain_state: dict = {}
            for segment in stream.segments(consume=True):
                started = time.perf_counter()
                try:
                    audio, sample_rate = self.synthesize_audio(segment, stream.language, gain_state)
                except Exception as exc:
                    print(f"[TTS ERROR]: {exc}")
                    continue
                print(f"[PERF] TTS segment: {len(segment)} characters in {time.perf_counter() - started:.3f}s")
                if not put((segment, _trim_edges(audio, sample_rate, segment), sample_rate)):
                    return
            put(None)

        threading.Thread(target=synthesize, name="tts-segments", daemon=True).start()
        output = None
        block_size = 2048
        try:
            while not stopped():
                try:
                    clip = clips.get(timeout=0.05)
                except queue.Empty:
                    continue
                if clip is None:
                    break
                segment, audio, sample_rate = clip
                if output is None:
                    output = sd.OutputStream(samplerate=sample_rate, channels=1, dtype="float32")
                    output.start()
                    playing_event.set()
                    if stream.started_at is not None:
                        print(f"[PERF] First audio {time.perf_counter() - stream.started_at:.3f}s after the request")
                    if on_started is not None:
                        on_started()
                    self._boost_current_process_session_volume()
                self._recent_speech.append((time.monotonic(), segment))
                samples = audio.reshape(-1, 1)
                for index in range(0, len(samples), block_size):
                    if stopped():
                        break
                    output.write(samples[index:index + block_size])
        finally:
            if output is not None:
                if stream.cancelled:
                    output.abort()
                else:
                    output.stop()
                output.close()
            playing_event.clear()
            interrupt_event.clear()
        return not stream.cancelled

    def play_audio_interruptible(
        self, audio, sample_rate: int, interrupt_event, playing_event, on_started=None
    ):
        if audio.ndim == 1:
            audio = audio.reshape(-1, 1)

        block_size = 2048
        try:
            with sd.OutputStream(
                samplerate=sample_rate,
                channels=audio.shape[1],
                dtype="float32",
            ) as stream:
                playing_event.set()
                if on_started is not None:
                    on_started()
                self._boost_current_process_session_volume()
                index = 0
                total = len(audio)
                while index < total:
                    if interrupt_event.is_set():
                        stream.abort()
                        break
                    end = min(index + block_size, total)
                    stream.write(audio[index:end])
                    index = end
        finally:
            playing_event.clear()
            interrupt_event.clear()

    def _boost_current_process_session_volume(self):
        try:
            boosted = boost_current_process_session_volume()
            if boosted and not self._session_volume_boost_logged:
                print("[AUDIO] Raised Alfred session volume to 100%.")
                self._session_volume_boost_logged = True
        except Exception as e:
            if not self._session_volume_boost_logged:
                print(f"[AUDIO] Failed to raise Alfred session volume: {e}")
                self._session_volume_boost_logged = True

    def _apply_tts_gain(self, audio, gain_state: dict | None = None):
        boosted = np.asarray(audio, dtype=np.float32)
        if boosted.size == 0:
            return boosted

        peak = float(np.max(np.abs(boosted))) * self.tts_gain
        gain = self.tts_gain * (0.98 / peak if peak > 0.98 else 1.0)
        if gain_state is not None:
            # One reply keeps one gain, so loudness does not jump between its segments.
            gain = gain_state.setdefault("gain", gain)
        return np.clip(boosted * gain, -0.98, 0.98)


def _trim_edges(audio, sample_rate: int, segment: str):
    """Replace the synthesizer's padding with a pause that fits the punctuation."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    loud = np.flatnonzero(np.abs(audio) > max(1e-4, 0.01 * float(np.max(np.abs(audio), initial=0.0))))
    if loud.size == 0:
        return audio
    pause = 0.18 if segment.rstrip("\"'»”)]").endswith((".", "!", "?", "…")) else 0.07
    start = max(0, int(loud[0]) - int(0.03 * sample_rate))
    speech = audio[start:min(audio.size, int(loud[-1]) + int(0.03 * sample_rate))]
    return np.concatenate((speech, np.zeros(int(pause * sample_rate), dtype=np.float32)))


class IMMDeviceEnumerator(IUnknown):
    _iid_ = GUID("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
    pass


class IMMDevice(IUnknown):
    _iid_ = GUID("{D666063F-1587-4E43-81F1-B948E807363F}")
    pass


class IAudioSessionManager2(IUnknown):
    _iid_ = GUID("{77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F}")
    pass


class IAudioSessionEnumerator(IUnknown):
    _iid_ = GUID("{E2F5BB11-0570-40CA-ACDD-3AA01277DEE8}")
    pass


class IAudioSessionControl(IUnknown):
    _iid_ = GUID("{F4B1A599-7266-4319-A8CA-E70ACB11E8CD}")
    pass


class IAudioSessionControl2(IUnknown):
    _iid_ = GUID("{bfb7ff88-7239-4fc9-8fa2-07c950be9c6d}")
    pass


class ISimpleAudioVolume(IUnknown):
    _iid_ = GUID("{87CE5498-68D6-44E5-9215-6DA47EF883D8}")
    pass


IMMDeviceEnumerator._methods_ = (
    COMMETHOD([], HRESULT, "EnumAudioEndpoints"),
    COMMETHOD([], HRESULT, "GetDefaultAudioEndpoint",
              (["in"], ctypes.c_int, "dataFlow"),
              (["in"], ctypes.c_int, "role"),
              (["out"], POINTER(POINTER(IMMDevice)), "ppDevice")),
    COMMETHOD([], HRESULT, "GetDevice"),
    COMMETHOD([], HRESULT, "RegisterEndpointNotificationCallback"),
    COMMETHOD([], HRESULT, "UnregisterEndpointNotificationCallback"),
)


IMMDevice._methods_ = (
    COMMETHOD([], HRESULT, "Activate",
              (["in"], POINTER(GUID), "iid"),
              (["in"], ctypes.c_ulong, "dwClsCtx"),
              (["in"], ctypes.c_void_p, "pActivationParams"),
              (["out"], POINTER(ctypes.c_void_p), "ppInterface")),
    COMMETHOD([], HRESULT, "OpenPropertyStore"),
    COMMETHOD([], HRESULT, "GetId"),
    COMMETHOD([], HRESULT, "GetState"),
)


IAudioSessionManager2._methods_ = (
    COMMETHOD([], HRESULT, "GetAudioSessionControl"),
    COMMETHOD([], HRESULT, "GetSimpleAudioVolume"),
    COMMETHOD([], HRESULT, "GetSessionEnumerator",
              (["out"], POINTER(POINTER(IAudioSessionEnumerator)), "SessionEnum")),
    COMMETHOD([], HRESULT, "RegisterSessionNotification"),
    COMMETHOD([], HRESULT, "UnregisterSessionNotification"),
    COMMETHOD([], HRESULT, "RegisterDuckNotification"),
    COMMETHOD([], HRESULT, "UnregisterDuckNotification"),
)


IAudioSessionEnumerator._methods_ = (
    COMMETHOD([], HRESULT, "GetCount",
              (["out"], POINTER(ctypes.c_int), "SessionCount")),
    COMMETHOD([], HRESULT, "GetSession",
              (["in"], ctypes.c_int, "SessionCount"),
              (["out"], POINTER(POINTER(IAudioSessionControl)), "Session")),
)


IAudioSessionControl._methods_ = (
    COMMETHOD([], HRESULT, "GetState"),
    COMMETHOD([], HRESULT, "GetDisplayName"),
    COMMETHOD([], HRESULT, "SetDisplayName"),
    COMMETHOD([], HRESULT, "GetIconPath"),
    COMMETHOD([], HRESULT, "SetIconPath"),
    COMMETHOD([], HRESULT, "GetGroupingParam"),
    COMMETHOD([], HRESULT, "SetGroupingParam"),
    COMMETHOD([], HRESULT, "RegisterAudioSessionNotification"),
    COMMETHOD([], HRESULT, "UnregisterAudioSessionNotification"),
)


IAudioSessionControl2._methods_ = (
    COMMETHOD([], HRESULT, "GetState"),
    COMMETHOD([], HRESULT, "GetDisplayName"),
    COMMETHOD([], HRESULT, "SetDisplayName"),
    COMMETHOD([], HRESULT, "GetIconPath"),
    COMMETHOD([], HRESULT, "SetIconPath"),
    COMMETHOD([], HRESULT, "GetGroupingParam"),
    COMMETHOD([], HRESULT, "SetGroupingParam"),
    COMMETHOD([], HRESULT, "RegisterAudioSessionNotification"),
    COMMETHOD([], HRESULT, "UnregisterAudioSessionNotification"),
    COMMETHOD([], HRESULT, "GetSessionIdentifier"),
    COMMETHOD([], HRESULT, "GetSessionInstanceIdentifier"),
    COMMETHOD([], HRESULT, "GetProcessId",
              (["out"], POINTER(ctypes.c_ulong), "pRetVal")),
    COMMETHOD([], HRESULT, "IsSystemSoundsSession"),
    COMMETHOD([], HRESULT, "SetDuckingPreference"),
)


ISimpleAudioVolume._methods_ = (
    COMMETHOD([], HRESULT, "SetMasterVolume",
              (["in"], ctypes.c_float, "fLevel"),
              (["in"], ctypes.c_void_p, "EventContext")),
    COMMETHOD([], HRESULT, "GetMasterVolume",
              (["out"], POINTER(ctypes.c_float), "pfLevel")),
    COMMETHOD([], HRESULT, "SetMute",
              (["in"], ctypes.c_bool, "bMute"),
              (["in"], ctypes.c_void_p, "EventContext")),
    COMMETHOD([], HRESULT, "GetMute",
              (["out"], POINTER(ctypes.c_bool), "pbMute")),
)


def boost_current_process_session_volume() -> bool:
    current_pid = os.getpid()
    ole32 = ctypes.windll.ole32
    coinitialize_result = ole32.CoInitialize(None)
    try:
        enumerator = CoCreateInstance(
            GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}"),
            IMMDeviceEnumerator,
            CLSCTX_ALL,
        )
        device = enumerator.GetDefaultAudioEndpoint(0, 1)
        manager = device.Activate(
            IAudioSessionManager2._iid_,
            CLSCTX_ALL,
            None,
        )
        session_manager = ctypes.cast(manager, POINTER(IAudioSessionManager2))
        session_enum = session_manager.GetSessionEnumerator()
        count = session_enum.GetCount()
        boosted = False
        for index in range(count):
            session_control = session_enum.GetSession(index)
            session_control2 = session_control.QueryInterface(IAudioSessionControl2)
            process_id = session_control2.GetProcessId()
            if process_id != current_pid:
                continue
            simple_volume = session_control.QueryInterface(ISimpleAudioVolume)
            simple_volume.SetMute(False, None)
            simple_volume.SetMasterVolume(1.0, None)
            boosted = True
        return boosted
    finally:
        if coinitialize_result in (0, 1):
            ole32.CoUninitialize()


def _speak_live_reply(stream: ReplyStream, reply_id: int, audio_engine, interrupt_event, playing_event,
                      input_server) -> None:
    """Show and speak a reply that is still being generated."""
    audible = threading.Event()

    def forward_text() -> None:
        for segment in stream.segments():
            if input_server is not None:
                input_server.notify_assistant_delta(reply_id, segment)
        if input_server is not None:
            input_server.notify_assistant_delta(reply_id, "", done=True)
            # The chat prompt returns at this signal, so it has to follow the whole text.
            audible.wait()
            input_server.notify_tts_playback_started(reply_id)
        if input_server is None or not input_server.has_chat_clients():
            print("AI:", stream.text)

    forwarding = threading.Thread(target=forward_text, name="reply-text", daemon=True)
    forwarding.start()
    try:
        if input_server is not None:
            input_server.notify_tts_started()
        if not audio_engine.play_reply_stream(stream, interrupt_event, playing_event, audible.set):
            print("[TTS] Reply interrupted.")
    except Exception as exc:
        print(f"[TTS ERROR]: {exc}")
    finally:
        audible.set()
        forwarding.join()
        if input_server is not None:
            input_server.notify_tts_finished()
            input_server.notify_assistant_replied(reply_id)


def speaker_loop(
    event_out,
    event_img,
    audio_engine: AudioEngine,
    interrupt_event,
    playing_event,
    output_dir: str,
    followup_signal_queue,
    input_server=None,
):
    reply_id = int(time.time() * 1000)
    while True:
        output = event_out.get()
        reply_id += 1
        interrupt_event.clear()
        if isinstance(output, ReplyStream):
            _speak_live_reply(output, reply_id, audio_engine, interrupt_event, playing_event, input_server)
            followup_signal_queue.put("assistant_replied")
            continue
        interim = isinstance(output, AssistantOutput) and output.interim
        reply_text = output.text if isinstance(output, AssistantOutput) else output
        if input_server is not None:
            input_server.notify_assistant_message(reply_text)
        if input_server is None or not input_server.has_chat_clients():
            print("AI:", reply_text)

        try:
            if input_server is not None:
                input_server.notify_tts_started()
            on_started = (
                (lambda current_reply_id=reply_id: input_server.notify_tts_playback_started(current_reply_id))
                if input_server is not None and not interim
                else None
            )
            if hasattr(audio_engine, "play_reply_stream"):
                audio_engine.play_reply_stream(
                    ReplyStream.from_text(reply_text), interrupt_event, playing_event, on_started)
            else:
                audio, sample_rate = audio_engine.synthesize_audio(reply_text)
                audio_engine.play_audio_interruptible(
                    audio, sample_rate, interrupt_event, playing_event, on_started=on_started)
        except Exception as e:
            print(f"[TTS ERROR]: {e}")
        finally:
            if input_server is not None:
                input_server.notify_tts_finished()
                if not interim:
                    input_server.notify_assistant_replied(reply_id)
            if not interim:
                followup_signal_queue.put("assistant_replied")

        while not event_img.empty():
            img = event_img.get()
            image_kind = "edited" if getattr(img, "name", "") == "edited.png" else "generated"
            output_path = os.path.join(output_dir, f"{image_kind}-{uuid.uuid4().hex[:12]}.png")
            with open(output_path, "wb") as f:
                f.write(img.read())
            print(f"[IMAGE] Saved image: {output_path}")
            try:
                os.startfile(output_path)
                print(f"[IMAGE] Opened generated image: {output_path}")
            except Exception as e:
                print(f"[IMAGE] Failed to open generated image: {e}")
