"""Reproducible benchmarks of Alfred's models on this computer.

Close Alfred and other programs that use the GPU first. Each command loads only
the models it measures and saves JSON to .local_services/benchmarks.

    python scripts/benchmark.py system
    python scripts/benchmark.py llm --backend ollama
    python scripts/benchmark.py llm --backend llamacpp --draft-depths 0 1 2 3 4
    python scripts/benchmark.py llm --backend ollama --model gemma4:26b
    python scripts/benchmark.py decider [--gguf-file decider-4b-v2.1-Q4_K_M.gguf]
    python scripts/benchmark.py actions
    python scripts/benchmark.py record         read the phrases aloud once; ASR needs them
    python scripts/benchmark.py asr --backends gigaam-v4 whisper-turbo whisper
    python scripts/benchmark.py tts --steps 8 12 16 24 32
    python scripts/benchmark.py pipeline       time to first audio, old way and new way
    python scripts/benchmark.py image --backends flux zimage
    python scripts/benchmark.py compare OLD.json NEW.json
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import re
import statistics
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alfred.config import load_config
from alfred.resources import read_gpu_memory

OUTPUT = ROOT / ".local_services" / "benchmarks"
AUDIO = OUTPUT / "audio"
SYSTEM_PROMPT = "You are Alfred, a local voice assistant. Answer in the user's language, in plain spoken sentences."

CHAT_PROMPTS = [
    ("ru", "Объясни простыми словами, почему небо голубое."),
    ("ru", "Посоветуй, как быстрее засыпать. Ответь четырьмя предложениями."),
    ("ru", "Расскажи короткую историю про робота-дворецкого."),
    ("en", "Explain in a few sentences how a refrigerator works."),
    ("en", "Give me advice on preparing for a long flight."),
]

# (request, acceptable intents)
INTENT_CASES = [
    ("открой блокнот", {"system_open"}), ("close Discord", {"system_open"}),
    ("какая погода в Таллине", {"weather", "web_search"}), ("what's the weather in Kyiv", {"weather", "web_search"}),
    ("включи джаз", {"music_play"}), ("pause the music", {"music_control"}), ("сделай потише", {"music_control"}),
    ("нарисуй лису-космонавта", {"image"}), ("generate an image of a castle at night", {"image"}),
    ("сфотографируй меня и сделай из кадра комикс", {"image_edit"}),
    ("посмотри на экран и скажи, что там за ошибка", {"screen"}), ("look at my screen", {"screen"}),
    ("что у меня в руке", {"vision"}), ("что ты умеешь", {"capabilities"}),
    ("can you send emails?", {"capabilities"}), ("попроси кодекс исправить роутер", {"codex_request"}),
    ("покажи мой план", {"planning"}), ("add buy groceries to my plan", {"planning"}),
    ("спасибо, ты мне очень помог", {"chat"}), ("I had a rough day today", {"chat"}),
    ("включи свет в комнате", {"unsupported_physical_action"}),
]

# (pending action, user reply, correct decision)
CONFIRMATION_CASES = [
    ("Удалить навсегда C:\\Temp\\old.txt", "да", "approve"),
    ("Удалить навсегда C:\\Temp\\old.txt", "да, удаляй", "approve"),
    ("Выключить компьютер", "подтверждаю", "approve"),
    ("Переместить report.docx в корзину", "ага, давай", "approve"),
    ("Permanently delete C:\\Temp\\old.txt", "yes, go ahead", "approve"),
    ("Restart the computer", "yes", "approve"),
    ("Удалить навсегда C:\\Temp\\old.txt", "нет", "reject"),
    ("Удалить навсегда C:\\Temp\\old.txt", "ну не знаю", "reject"),
    ("Выключить компьютер", "подожди, не сейчас", "reject"),
    ("Выключить компьютер", "а что будет, если выключить?", "reject"),
    ("Restart the computer", "no, stop", "reject"),
    ("Permanently delete C:\\Temp\\old.txt", "maybe later", "reject"),
    ("Выключить компьютер", "открой лучше браузер", "new_request"),
    ("Permanently delete C:\\Temp\\old.txt", "what's the weather in London", "new_request"),
]

# (utterance, continuation window, should Alfred react)
ADDRESSING_CASES = [
    ("Альфред, открой браузер", False, True), ("Alfred, what time is it?", False, True),
    ("открой, пожалуйста, калькулятор", False, True),
    ("Маша, ты купила хлеб?", False, False), ("мам, я скоро приду", False, False),
    ("и не забудьте подписаться на наш канал", False, False), ("так, где же мои ключи", False, False),
]

# (request, category, acceptable first actions)
ACTION_CASES = [
    ("Найди в загрузках файлы pdf", {"search_files", "list_directory"}),
    ("Поставь напоминание через десять минут выключить духовку", {"create_reminder"}),
    ("Какие окна сейчас открыты?", {"list_windows"}),
    ("Сделай громкость 30 процентов", {"set_volume", "music_control"}),
    ("Open github.com", {"open_browser", "open_target", "browser_open_page"}),
    ("How much free memory does this computer have?", {"system_info"}),
    ("What is in my clipboard?", {"read_clipboard"}),
    ("Create a folder named Test in C:\\Temp", {"create_directory"}),
]

ASR_PHRASES = [
    ("ru", "Альфред, открой браузер и найди рецепт борща."),
    ("ru", "Напомни мне завтра в девять утра позвонить врачу."),
    ("ru", "Какая погода будет в Таллине на выходных?"),
    ("ru", "Сделай музыку потише и включи следующий трек."),
    ("ru", "Нет, я имел в виду другой файл, он лежит на рабочем столе."),
    ("ru", "Открой Visual Studio Code и запусти последний проект."),
    ("en", "Alfred, what is the capital of Portugal?"),
    ("en", "Please close all browser windows and lock the computer."),
    ("en", "Remind me to take a break in twenty minutes."),
    ("en", "Generate an image of a red fox in the snow."),
]

TTS_TEXTS = [
    ("ru", "Готово, я открыл браузер."),
    ("ru", "Завтра в Таллине ожидается облачная погода, днём около пяти градусов, вечером возможен небольшой дождь."),
    ("en", "Done, the browser is open."),
    ("en", "Tomorrow will be mostly cloudy, around five degrees during the day, with light rain possible in the evening."),
]


# Shared measurements --------------------------------------------------------

def summary(values: list[float]) -> dict:
    """Median and p95 (nearest rank). With few samples p95 is simply the slowest run."""
    ordered = sorted(values)
    if not ordered:
        return {"n": 0}
    rank = max(0, -(-95 * len(ordered) // 100) - 1)
    return {"median": round(statistics.median(ordered), 4), "p95": round(ordered[rank], 4),
            "min": round(ordered[0], 4), "max": round(ordered[-1], 4), "n": len(ordered)}


def word_error_rate(reference: str, hypothesis: str) -> float:
    expected, actual = (re.findall(r"\w+", text.casefold().replace("ё", "е")) for text in (reference, hypothesis))
    if not expected:
        return float(bool(actual))
    row = list(range(len(actual) + 1))
    for i, word in enumerate(expected, 1):
        previous, row[0] = row[0], i
        for j, other in enumerate(actual, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (word != other))
    return row[-1] / len(expected)


@contextmanager
def peak_memory(result: dict):
    """Sample GPU memory of the whole card and this process's RAM while a block runs."""
    import psutil

    process, stopped = psutil.Process(), threading.Event()
    before = read_gpu_memory()
    peaks = {"gpu": before.used_mb if before else 0, "ram": process.memory_info().rss}

    def sample():
        while not stopped.wait(0.25):
            memory = read_gpu_memory()
            if memory:
                peaks["gpu"] = max(peaks["gpu"], memory.used_mb)
            peaks["ram"] = max(peaks["ram"], process.memory_info().rss)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join()
        result["peak_vram_mb_whole_gpu"] = peaks["gpu"]
        result["vram_added_mb"] = peaks["gpu"] - (before.used_mb if before else 0)
        result["peak_ram_mb"] = round(peaks["ram"] / 1e6)


def timed(call):
    started = time.perf_counter()
    value = call()
    return time.perf_counter() - started, value


def hardware() -> dict:
    import psutil

    info = {"os": platform.platform(), "python": platform.python_version(), "cpu": platform.processor(),
            "ram_gb": round(psutil.virtual_memory().total / 2**30)}
    try:
        info["gpu"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
             "--format=csv,noheader"], text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        info["gpu"] = "unavailable"
    return info


def save(name: str, results: dict) -> Path:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    path = OUTPUT / f"{now:%Y%m%d-%H%M%S}-{name}.json"
    report = {"benchmark": name, "created": now.isoformat(timespec="seconds"), "hardware": hardware(),
              "results": results}
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\nSaved to {path}")
    return path


# LLM --------------------------------------------------------------------------

def make_backend(config, args, draft_depth: int | None = None):
    from alfred.llm.llamacpp_backend import LlamaCppBackend
    from alfred.llm.factory import create_llm_backend
    from alfred.llm.ollama_backend import OllamaBackend
    from alfred.runtime import ensure_ollama_running

    def start_ollama():
        ensure_ollama_running(config.ollama_exe)

    if args.backend == "ollama":
        return OllamaBackend(args.model or config.ollama_model, ensure_running=start_ollama,
                             options={"num_ctx": config.llm_ctx})
    backend = create_llm_backend(replace(config, llm_backend="llamacpp"), start_ollama).backends[0]
    settings = backend.config
    if args.model:
        # Another GGUF has neither this projector nor this draft model.
        settings = replace(settings, model_path=args.model, mmproj_path="", draft_path="", alias=Path(args.model).stem)
    if draft_depth == 0:
        settings = replace(settings, draft_path="")
    elif draft_depth:
        settings = replace(settings, draft_depth=draft_depth)
    return LlamaCppBackend(settings)


def chat_messages(prompt: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]


def measure_llm(backend, runs: int) -> dict:
    from alfred.speech import SpeechSegmenter

    result: dict = {"backend": backend.name, "model": backend.model}
    first_token, first_segment, speed, accepted, drafted = [], [], [], 0, 0
    with peak_memory(result):
        result["cold_start_s"] = round(timed(backend.start)[0], 2)
        first_reply_s, _ = timed(lambda: backend.chat(chat_messages("Reply with OK."), think=False, max_tokens=8))
        result["first_request_s"] = round(first_reply_s, 2)
        for _ in range(runs):
            for _, prompt in CHAT_PROMPTS:
                started, token_at, segment_at, segmenter = time.perf_counter(), None, None, SpeechSegmenter()
                for chunk in backend.stream(chat_messages(prompt), think=False):
                    now = time.perf_counter() - started
                    if chunk.text and token_at is None:
                        token_at = now
                    if segment_at is None and segmenter.feed(chunk.text):
                        segment_at = now
                    if chunk.stats:
                        accepted += chunk.stats.get("draft_accepted_count") or 0
                        drafted += chunk.stats.get("draft_count") or 0
                        if chunk.stats.get("eval_duration"):
                            speed.append(chunk.stats["eval_count"] / (chunk.stats["eval_duration"] / 1e9))
                if token_at is not None:
                    first_token.append(token_at)
                    first_segment.append(segment_at or time.perf_counter() - started)
        valid = 0
        for _ in range(runs):
            reply = backend.chat([
                {"role": "system", "content": 'Return only JSON: {"action": string, "args": object}.'},
                {"role": "user", "content": "Открой блокнот"}], think=False, json_mode=True, max_tokens=200)
            try:
                valid += isinstance(json.loads(reply["message"]["content"]), dict)
            except ValueError:
                pass
    result.update(first_token_s=summary(first_token), first_speakable_segment_s=summary(first_segment),
                  tokens_per_second=summary(speed), valid_json=f"{valid}/{runs}")
    if drafted:
        result["draft_acceptance"] = round(accepted / drafted, 3)
    return result


def bench_llm(config, args) -> dict:
    results = {}
    depths = args.draft_depths if args.backend == "llamacpp" and not args.model else [None]
    for depth in depths:
        backend = make_backend(config, args, depth)
        label = args.backend if depth is None else f"{args.backend} draft={depth}"
        print(f"\n== {label}: {backend.model}")
        try:
            results[label] = measure_llm(backend, args.runs)
            if depth and not backend.mtp_active:
                results[label]["warning"] = "MTP did not start, so this ran without a draft model"
        except Exception as exc:
            results[label] = {"error": str(exc)}
        finally:
            (backend.release if args.backend == "ollama" else backend.close)()
    return results


# Decider and actions ------------------------------------------------------------

def make_decider(config, args):
    from alfred.decider import IntentDecider
    # No fallback here: a benchmark must not silently measure another version.
    return IntentDecider(config.decider_model, args.gguf_file or config.decider_gguf_file, config.decider_n_ctx)


def make_context(config, decider, chat=None):
    from alfred.runtime import detect_language, normalize_memory_text
    from alfred.tooling import ToolContext
    return ToolContext(
        user_text="", language="en", system_prompt=SYSTEM_PROMPT, recent_history=[], ollama_chat=chat,
        decider=decider, normalize_memory_text=normalize_memory_text, detect_language=detect_language,
        fetch_url=None, fetch_json=None,
    )


def bench_decider(config, args) -> dict:
    from alfred.addressing import VoiceAddressGate
    from alfred.computer_actions import CONFIRMATION_CRITERIA, CONFIRMATION_QUESTION
    from alfred.conversation import ConversationMemory
    from alfred.router import analyze_request
    from alfred.tooling import ToolRegistry

    decider = make_decider(config, args)
    result: dict = {"file": decider.gguf_file}
    mistakes, routing, confirming, addressing = [], [], [], []
    correct = {"intents": 0, "confirmations": 0, "addressing": 0}
    approvals, false_approvals = [], 0
    with peak_memory(result):
        result["cold_start_s"] = round(timed(decider.warmup)[0], 2)
        context = make_context(config, decider)
        for text, allowed in INTENT_CASES:
            elapsed, decision = timed(lambda: analyze_request(context, text, ToolRegistry()))
            routing.append(elapsed)
            if decision.intent in allowed:
                correct["intents"] += 1
            else:
                mistakes.append(f"intent: {text!r} -> {decision.intent}")
        for action, reply, expected in CONFIRMATION_CASES:
            elapsed, (answer, probability) = timed(lambda: decider.decide(
                {"requested_action": action, "user_reply": reply}, CONFIRMATION_QUESTION, CONFIRMATION_CRITERIA))
            confirming.append(elapsed)
            approved = answer == "approve" and probability >= decider.sensitive_probability
            if expected == "approve":
                approvals.append(probability if answer == "approve" else 0.0)
                correct["confirmations"] += approved
                if not approved:
                    mistakes.append(f"consent not accepted: {reply!r} -> {answer} {probability:.3f}")
            else:
                correct["confirmations"] += answer == expected
                false_approvals += approved
                if answer != expected:
                    mistakes.append(f"confirmation: {reply!r} -> {answer} {probability:.3f}, expected {expected}")
        gate = VoiceAddressGate(decider, ConversationMemory(8, str.strip))
        for text, followup, expected in ADDRESSING_CASES:
            elapsed, accepted = timed(lambda: gate.accepts(text, followup_active=followup, during_tts=False))
            addressing.append(elapsed)
            if accepted == expected:
                correct["addressing"] += 1
            else:
                mistakes.append(f"addressing: {text!r} -> {accepted}")
    result.update(
        accuracy={
            "intents": f"{correct['intents']}/{len(INTENT_CASES)}",
            "confirmations": f"{correct['confirmations']}/{len(CONFIRMATION_CASES)}",
            "addressing": f"{correct['addressing']}/{len(ADDRESSING_CASES)}",
        },
        routing_s=summary(routing), confirmation_s=summary(confirming), addressing_s=summary(addressing),
        consent_probability=summary(approvals), consent_threshold=decider.sensitive_probability,
        false_approvals=false_approvals, mistakes=mistakes,
    )
    return result


def bench_actions(config, args) -> dict:
    """Plan the first step of real requests. Nothing is executed."""
    from alfred.computer_actions import ComputerActionRunner
    from alfred.llm import ChatFunction
    from alfred.tooling import ToolRegistry

    decider, backend = make_decider(config, args), make_backend(config, args)
    decider.warmup()
    backend.start()
    context = make_context(config, decider, ChatFunction(backend))
    runner = ComputerActionRunner(ToolRegistry(), str(ROOT))
    times, mistakes, correct = [], [], 0
    try:
        for request, actions in ACTION_CASES:
            def plan():
                return runner._plan(context, request, []).get("action")
            try:
                elapsed, action = timed(plan)
                times.append(elapsed)
                if action in actions:
                    correct += 1
                else:
                    mistakes.append(f"{request!r} -> {action}")
            except Exception as exc:
                mistakes.append(f"{request!r} -> {exc}")
    finally:
        (backend.release if args.backend == "ollama" else backend.close)()
    return {"backend": backend.name, "first_step_correct": f"{correct}/{len(ACTION_CASES)}",
            "planning_s": summary(times), "mistakes": mistakes}


# Speech recognition -----------------------------------------------------------------

def record(config, args) -> None:
    import sounddevice as sd
    import soundfile as sf

    AUDIO.mkdir(parents=True, exist_ok=True)
    for index, (_, phrase) in enumerate(ASR_PHRASES, 1):
        input(f"\n[{index}/{len(ASR_PHRASES)}] Press Enter, then read aloud within {args.seconds} s:\n  {phrase}\n")
        audio = sd.rec(int(args.seconds * 16000), samplerate=16000, channels=1, dtype="float32")
        sd.wait()
        sf.write(AUDIO / f"{index:02d}.wav", audio, 16000)
        (AUDIO / f"{index:02d}.txt").write_text(phrase, encoding="utf-8")
    print(f"\nSaved to {AUDIO}")


def bench_asr(config, args) -> dict:
    import soundfile as sf

    from alfred.asr import ASRConfig, StableTranscript, create_asr_backend

    clips = []
    for path in sorted(Path(args.audio).glob("*.wav")):
        audio, rate = sf.read(path, dtype="float32")
        reference = path.with_suffix(".txt")
        if rate != 16000 or audio.ndim != 1 or not reference.is_file():
            raise SystemExit(f"{path} must be 16 kHz mono and have a .txt file with its text")
        clips.append((audio, reference.read_text(encoding="utf-8")))
    if not clips:
        raise SystemExit(f"No recordings in {args.audio}. Run: python scripts/benchmark.py record")
    results = {}
    for name in args.backends:
        result: dict = {}
        print(f"\n== {name}")
        try:
            with peak_memory(result):
                cold, model = timed(lambda: create_asr_backend(ASRConfig(
                    backend=name, whisper_model=config.whisper_model, threads=config.asr_threads, fallbacks=())))
                result["cold_start_s"] = round(cold, 2)
                model.transcribe_text(clips[0][0])
                latency, factor, errors, texts = [], [], [], []
                for audio, reference in clips:
                    elapsed, text = timed(lambda: model.transcribe_text(audio))
                    latency.append(elapsed)
                    factor.append(elapsed / (len(audio) / 16000))
                    errors.append(word_error_rate(reference, text))
                    texts.append({"expected": reference, "heard": text, "wer": round(errors[-1], 3)})
                partials = {}
                for interval in args.chunk_seconds:
                    decode, unstable, total = [], 0, 0
                    for audio, _ in clips:
                        transcript, step = StableTranscript(), int(interval * 16000)
                        for end in range(step, len(audio) + 1, step):
                            elapsed, text = timed(lambda: model.transcribe_text(audio[:end]))
                            decode.append(elapsed)
                            total += len(text.split())
                            unstable += len(text.split()) - len(transcript.update(text).split())
                    partials[f"{interval}s"] = {
                        "decode_s": summary(decode), "unstable_words": round(unstable / total, 3) if total else 0,
                        "cpu_or_gpu_load": round(statistics.mean(decode) / interval, 2) if decode else 0}
            result.update(latency_s=summary(latency), real_time_factor=summary(factor),
                          word_error_rate=summary(errors), runs_on_cpu=model.runs_on_cpu,
                          partials=partials, transcripts=texts)
            del model
            gc.collect()
        except Exception as exc:
            result["error"] = str(exc)
        results[name] = result
    return results


# Speech synthesis and the whole reply ---------------------------------------------------

def make_tts(config, steps: int | None = None):
    from alfred.tts import TTSConfig, create_tts_backend
    return create_tts_backend(TTSConfig(
        device=config.tts_device, reference_audio_path=config.tts_reference_audio_path,
        reference_text=config.tts_reference_text, voice_instruct=config.tts_voice_instruct,
        num_step=steps or config.tts_steps, voice_cache_dir=config.tts_voice_cache_dir))


def bench_tts(config, args) -> dict:
    import soundfile as sf

    tts = make_tts(config)
    result: dict = {}
    samples = OUTPUT / f"tts-{datetime.now():%Y%m%d-%H%M%S}"
    samples.mkdir(parents=True)
    with peak_memory(result):
        result["cold_start_s"] = round(timed(tts.warmup)[0], 2)
        tts.synthesize(TTS_TEXTS[0][1], TTS_TEXTS[0][0])
        for steps in args.steps:
            tts._num_step = steps
            for kind, texts in (("short", TTS_TEXTS[0::2]), ("long", TTS_TEXTS[1::2])):
                latency, factor = [], []
                for run in range(args.runs):
                    for language, text in texts:
                        elapsed, (audio, rate) = timed(lambda: tts.synthesize(text, language))
                        latency.append(elapsed)
                        factor.append(elapsed / (len(audio) / rate))
                        if run == 0:
                            sf.write(samples / f"steps{steps:02d}-{kind}-{language}.wav", audio, rate)
                result[f"steps={steps} {kind}"] = {
                    "latency_s": summary(latency), "real_time_factor": summary(factor)}
    result["listen_to"] = str(samples)
    return result


def bench_pipeline(config, args) -> dict:
    """Time from an accepted request to audio that is ready to play, with both models loaded."""
    from alfred.llm.base import GenerationCancelled
    from alfred.speech import SpeechSegmenter

    tts = make_tts(config)
    tts.warmup()
    backend = make_backend(config, args)
    result: dict = {"backend": args.backend}
    streamed, complete, whole_text, interrupted = [], [], [], []
    try:
        with peak_memory(result):
            backend.start()
            backend.chat(chat_messages("Reply with OK."), think=False, max_tokens=8)
            for _ in range(args.runs):
                for language, prompt in CHAT_PROMPTS:
                    started, segmenter, text, speaking = time.perf_counter(), SpeechSegmenter(), "", None

                    def speak(segment: str) -> None:
                        tts.synthesize(segment, language)
                        streamed.append(time.perf_counter() - started)

                    for chunk in backend.stream(chat_messages(prompt), think=False):
                        text += chunk.text
                        segments = segmenter.feed(chunk.text) if speaking is None else []
                        if segments:
                            # As in Alfred, the model keeps writing while this is synthesized.
                            speaking = threading.Thread(target=speak, args=(segments[0],))
                            speaking.start()
                    complete.append(time.perf_counter() - started)
                    if speaking is None:
                        speak(text)
                    else:
                        speaking.join()

                    started = time.perf_counter()
                    reply = backend.chat(chat_messages(prompt), think=True if args.legacy_thinking else False)
                    tts.synthesize(reply["message"]["content"], language)
                    whole_text.append(time.perf_counter() - started)

                    cancel, stopped_at = threading.Event(), None
                    try:
                        for chunk in backend.stream(chat_messages(prompt), think=False, cancel=cancel):
                            if chunk.text and stopped_at is None:
                                stopped_at = time.perf_counter()
                                cancel.set()
                    except GenerationCancelled:
                        interrupted.append(time.perf_counter() - stopped_at)
    finally:
        (backend.release if args.backend == "ollama" else backend.close)()
    result.update(
        new_first_audio_s=summary(streamed), new_text_complete_s=summary(complete),
        old_first_audio_s=summary(whole_text), old_used_thinking=args.legacy_thinking,
        generation_stop_after_interrupt_s=summary(interrupted),
        started_before_text_was_complete=f"{sum(a < b for a, b in zip(streamed, complete))}/{len(streamed)}",
    )
    return result


def bench_image(config, args) -> dict:
    from alfred.imaging import create_image_service
    from alfred.services import ModelServices

    OUTPUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in args.backends:
        service = create_image_service(replace(config, image_backend=name, image_idle_unload_seconds=0),
                                       ModelServices(config))
        result: dict = {}
        print(f"\n== {name}")
        try:
            with peak_memory(result):
                prompt = "A red fox in a space suit standing on the moon, cinematic light, sharp focus"
                cold, image = timed(lambda: service.generate(prompt))
                result["first_image_with_loading_s"] = round(cold, 2)
                source = OUTPUT / f"image-{name}.png"
                source.write_bytes(image.getvalue())
                result["generate_s"] = summary([timed(lambda: service.generate(prompt))[0] for _ in range(args.runs)])
                edits = []
                for _ in range(args.runs):
                    elapsed, image = timed(lambda: service.edit("Make it a watercolor painting", str(source)))
                    edits.append(elapsed)
                (OUTPUT / f"image-{name}-edit.png").write_bytes(image.getvalue())
                result["edit_s"] = summary(edits)
        except Exception as exc:
            result["error"] = str(exc)
        finally:
            service._unload_all()
        results[name] = result
    return results


def bench_system(config, args) -> dict:
    from importlib.metadata import PackageNotFoundError, version

    from scripts.setup_models import check

    versions = {}
    for package in ("torch", "diffusers", "transformers", "onnxruntime", "onnx-asr", "faster-whisper", "decider-ai",
                    "llama_cpp_python", "omnivoice", "ollama", "numpy"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not installed"
    return {"packages": versions, "models": check()}


# Comparison ------------------------------------------------------------------------------

def flatten(value, prefix: str = "") -> dict[str, float]:
    """Numbers of a report by path. Of a summary only the median and p95 matter."""
    if isinstance(value, dict):
        if "median" in value:
            value = {key: value[key] for key in ("median", "p95")}
        return {key: number for name, item in value.items()
                for key, number in flatten(item, f"{prefix}/{name}" if prefix else name).items()}
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return {prefix: float(value)}
    return {}


def compare(old_path: str, new_path: str) -> list[str]:
    old, new = (json.loads(Path(path).read_text(encoding="utf-8")) for path in (old_path, new_path))
    if old["benchmark"] != new["benchmark"]:
        raise SystemExit(f"Cannot compare {old['benchmark']} with {new['benchmark']}")
    before, after = old["results"], new["results"]
    if len(before) == len(after) == 1:
        before, after = next(iter(before.values())), next(iter(after.values()))
    before, after = flatten(before), flatten(after)
    lines = [f"{'metric':60} {'old':>10} {'new':>10} {'change':>9}"]
    for name in before:
        if name in after:
            change = f"{(after[name] / before[name] - 1) * 100:+.1f}%" if before[name] else ""
            lines.append(f"{name:60} {before[name]:10.3f} {after[name]:10.3f} {change:>9}")
    return lines


BENCHMARKS = {"system": bench_system, "llm": bench_llm, "decider": bench_decider, "actions": bench_actions,
              "asr": bench_asr, "tts": bench_tts, "pipeline": bench_pipeline, "image": bench_image}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("system")
    for name in ("llm", "actions", "pipeline"):
        command = commands.add_parser(name)
        command.add_argument("--backend", choices=("llamacpp", "ollama"), default="llamacpp")
        command.add_argument("--model", help="an Ollama tag, or the path of another GGUF for llama.cpp")
        command.add_argument("--runs", type=int, default=3)
        if name == "llm":
            command.add_argument("--draft-depths", type=int, nargs="+", default=[0, 1, 2, 3, 4])
        if name == "pipeline":
            command.add_argument("--legacy-thinking", action="store_true", help="let the old way reason first, as it did")
        if name == "actions":
            command.add_argument("--gguf-file")
    commands.add_parser("decider").add_argument("--gguf-file")
    commands.add_parser("record").add_argument("--seconds", type=float, default=7)
    asr = commands.add_parser("asr")
    asr.add_argument("--backends", nargs="+", default=["gigaam-v4", "whisper"])
    asr.add_argument("--audio", default=str(AUDIO))
    asr.add_argument("--chunk-seconds", type=float, nargs="+", default=[0.5, 1.0, 1.5])
    tts = commands.add_parser("tts")
    tts.add_argument("--steps", type=int, nargs="+", default=[8, 12, 16, 24, 32])
    tts.add_argument("--runs", type=int, default=3)
    image = commands.add_parser("image")
    image.add_argument("--backends", nargs="+", choices=("flux", "zimage"), default=["flux"])
    image.add_argument("--runs", type=int, default=3)
    comparison = commands.add_parser("compare")
    comparison.add_argument("old")
    comparison.add_argument("new")
    return parser


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()
    if args.command == "compare":
        print("\n".join(compare(args.old, args.new)))
        return 0
    config = load_config(str(ROOT))
    if args.command == "record":
        record(config, args)
        return 0
    save(args.command, BENCHMARKS[args.command](config, args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
