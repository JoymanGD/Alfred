import time
from collections import deque

import numpy as np
import sounddevice as sd
import torch

from alfred.asr import Recognizer, StableTranscript, sounds_finished


def transcribe_audio(local_asr_model, audio: np.ndarray, hotwords: list[str] | None = None) -> str:
    backend_transcribe = getattr(local_asr_model, "transcribe_text", None)
    if backend_transcribe is not None:
        return backend_transcribe(audio)
    transcribe_kwargs = {"suppress_tokens": [-1]}
    if hotwords:
        transcribe_kwargs["hotwords"] = ",".join(hotwords)
    segments, _ = local_asr_model.transcribe(audio, **transcribe_kwargs)
    return "".join(seg.text for seg in segments).strip()


def mic_listener(
    input_sink,
    get_vad_model,
    get_asr_model,
    min_speech_seconds: float,
    end_silence_seconds: float,
    pre_speech_seconds: float,
    conversation_context_seconds: float,
    tts_playing_event,
    followup_signal_queue,
    restart_signal_queue,
    hotwords: list[str] | None,
    normalize_text,
    fast_end_silence_seconds: float = 0.0,
    partial_interval_seconds: float = 0.0,
):
    """Forward complete utterances to the core.

    With ``fast_end_silence_seconds`` the utterance is recognized during the
    pause. If the text sounds finished, the turn ends there; otherwise the full
    ``end_silence_seconds`` applies and the same text is reused. Resumed speech
    discards that text. Partial text is only displayed and never submitted.
    """
    while True:
        if hasattr(input_sink, "wait_until_ready"):
            input_sink.wait_until_ready()
        recognizer = None
        try:
            local_vad_model = get_vad_model()
            local_asr_model = get_asr_model()
            recognizer = Recognizer(lambda audio: transcribe_audio(local_asr_model, audio, hotwords=hotwords))

            sample_rate = 16000
            block_size = 512
            min_speech_samples = int(sample_rate * min_speech_seconds)
            silence_blocks_to_end = max(1, int(end_silence_seconds * sample_rate / block_size))
            fast_silence_blocks = int(fast_end_silence_seconds * sample_rate / block_size)
            if fast_silence_blocks >= silence_blocks_to_end:
                fast_silence_blocks = 0
            # Recognition starts a little before the earliest possible end of the turn.
            early_decode_blocks = max(1, fast_silence_blocks // 2) if fast_silence_blocks else 0
            partial_blocks = int(partial_interval_seconds * sample_rate / block_size)
            pre_speech_blocks = max(1, int(pre_speech_seconds * sample_rate / block_size))

            print(
                f"[ASR] Microphone listener started. pre_speech={pre_speech_seconds:.2f}s, "
                f"conversation_context={conversation_context_seconds:.2f}s"
            )

            with sd.InputStream(
                channels=1,
                samplerate=sample_rate,
                dtype="float32",
                blocksize=block_size,
            ) as stream:
                speech_chunks = []
                silence_block_count = 0
                utterance_active = False
                pre_speech_buffer = deque(maxlen=pre_speech_blocks)
                conversation_until = 0.0
                assistant_audio_tail_until = 0.0
                speech_started_during_tts = False
                speech_started_after_tts = False
                speech_started_in_conversation = False
                early_result = None
                partial_result = None
                blocks_since_partial = 0
                transcript = StableTranscript()

                while True:
                    if hasattr(input_sink, "is_ready") and not input_sink.is_ready:
                        print("[ASR] Core is loading; pausing microphone input.")
                        break
                    while not followup_signal_queue.empty():
                        followup_signal_queue.get_nowait()
                        conversation_until = time.monotonic() + conversation_context_seconds
                        assistant_audio_tail_until = time.monotonic() + 1.2
                        print("[VOICE] Conversation continuation window refreshed.")

                    if not restart_signal_queue.empty():
                        restart_signal_queue.get_nowait()
                        print("[ASR] Restart requested, recreating microphone stream.")
                        break

                    block, _ = stream.read(block_size)
                    pcm = block[:, 0].astype(np.float32)
                    pcm_tensor = torch.from_numpy(pcm)
                    speech_prob = local_vad_model(pcm_tensor, sample_rate).item()
                    speaking_now = speech_prob > 0.35
                    pre_speech_buffer.append(pcm.copy())

                    if partial_result is not None and partial_result.done():
                        _show_partial(input_sink, partial_result, transcript)
                        partial_result = None

                    if speaking_now:
                        if not utterance_active:
                            speech_chunks = list(pre_speech_buffer)
                            speech_started_during_tts = tts_playing_event.is_set()
                            speech_started_after_tts = time.monotonic() < assistant_audio_tail_until
                            speech_started_in_conversation = time.monotonic() < conversation_until
                            transcript = StableTranscript()
                            blocks_since_partial = 0
                        speech_chunks.append(pcm)
                        silence_block_count = 0
                        utterance_active = True
                        early_result = None  # it would miss the words being spoken now
                        blocks_since_partial += 1
                        if partial_blocks and blocks_since_partial >= partial_blocks and not recognizer.busy:
                            partial_result = recognizer.submit(np.concatenate(speech_chunks))
                            blocks_since_partial = 0
                        continue

                    if utterance_active:
                        speech_chunks.append(pcm)
                        silence_block_count += 1
                        long_enough = sum(len(chunk) for chunk in speech_chunks) >= min_speech_samples

                        if silence_block_count < silence_blocks_to_end:
                            if not fast_silence_blocks or not long_enough:
                                continue
                            if early_result is None and silence_block_count >= early_decode_blocks:
                                early_result = recognizer.submit(np.concatenate(speech_chunks))
                            if (silence_block_count < fast_silence_blocks or early_result is None
                                    or not early_result.done() or early_result.exception() is not None
                                    or not sounds_finished(early_result.result())):
                                continue

                        audio = np.concatenate(speech_chunks)
                        finished_result, early_result = early_result, None
                        partial_result = None
                        speech_chunks = []
                        silence_block_count = 0
                        utterance_active = False
                        pre_speech_buffer.clear()

                        if len(audio) < min_speech_samples:
                            continue

                        text = (finished_result or recognizer.submit(audio)).result()
                        if text:
                            print(f"[ASR HEARD]: {text}")
                            input_sink.submit_voice_candidate(
                                normalize_text(text),
                                followup_active=speech_started_in_conversation,
                                during_tts=speech_started_during_tts,
                                recent_tts=speech_started_after_tts,
                                audio=audio,
                                uncertain=getattr(text, "uncertain", ()),
                            )
        except Exception as e:
            print(f"[ASR ERROR]: microphone listener crashed, restarting: {e}")
            time.sleep(0.5)
        finally:
            if recognizer is not None:
                recognizer.close()


def _show_partial(input_sink, result, transcript: StableTranscript) -> None:
    if result.exception() is not None:
        return
    text = result.result()
    if not text:
        return
    stable = transcript.update(text)
    notify = getattr(input_sink, "submit_voice_partial", None)
    if notify is not None:
        notify(stable)
