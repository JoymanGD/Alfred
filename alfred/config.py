import os
from dataclasses import dataclass

from alfred import model_files


def _parse_csv_env(value: str | None, default: list[str]) -> list[str]:
    if not value:
        return default
    items = [item.strip() for item in value.split(",")]
    return [item for item in items if item] or default


def _parse_int_csv_env(value: str | None, default: list[int]) -> list[int]:
    if not value:
        return default
    items: list[int] = []
    for item in value.split(","):
        stripped = item.strip()
        if not stripped:
            continue
        try:
            items.append(int(stripped))
        except ValueError:
            continue
    return items or default


def _get_env(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


def _get_env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


# Replaced by the backend that actually started, which may be the fallback.
LLM_PLACEHOLDER = "<active language model>"


@dataclass(frozen=True)
class AppConfig:
    base_dir: str
    codex_exe: str
    ollama_model: str
    vision_model: str
    vision_gpu_layers: int
    llm_backend: str
    ollama_num_ctx: int
    llamacpp_exe: str
    llamacpp_model: str
    llamacpp_mmproj: str
    llamacpp_draft: str
    llamacpp_alias: str
    llamacpp_port: int
    llamacpp_log: str
    mtp_enabled: bool
    mtp_draft_depth: int
    llm_ctx: int
    llm_gpu_layers: str
    llm_flash_attention: str
    llm_kv_cache_type: str
    chat_thinking: bool
    vane_url: str
    vane_embedding_model: str
    vane_fallback_embedding_model: str
    vane_timeout: float
    searxng_url: str
    decider_model: str
    decider_gguf_file: str
    decider_fallback_gguf_file: str
    decider_sensitive_probability: float
    decider_n_ctx: int
    ollama_exe: str
    asr_backend: str
    asr_threads: int
    asr_quantization: str
    asr_language: str
    whisper_model: str
    whisper_compute_type: str
    max_history_messages: int
    min_speech_seconds: float
    end_silence_seconds: float
    fast_end_silence_seconds: float
    partial_interval_seconds: float
    pre_speech_seconds: float
    conversation_context_seconds: float
    tts_gain: float
    tts_device: str
    tts_reference_audio_path: str
    tts_reference_text: str
    tts_voice_instruct: str
    tts_steps: int
    tts_voice_cache_dir: str
    tts_prefetch: int
    residency_llm: str
    residency_tts: str
    image_backend: str
    image_idle_unload_seconds: float
    flux_model_id: str
    flux_steps: int
    flux_guidance_scale: float
    flux_width: int
    flux_height: int
    flux_offload: str
    flux_required_mb: int
    image_model_id: str
    image_torch_dtype: str
    image_device: str
    image_steps: int
    image_width: int
    image_height: int
    image_guidance_scale: float
    image_sampler: str
    image_attention_backend: str
    image_compile: bool
    image_cpu_offload: bool
    camera_enabled: bool
    camera_indexes: list[int]
    camera_warmup_frames: int
    camera_width: int
    camera_height: int
    system_prompt: str
    plan_storage_path: str
    memory_storage_path: str
    max_long_term_facts: int
    agent_max_steps: int
    agent_max_seconds: float
    skills_enabled: bool
    codex_first: bool
    skills_dir: str
    hearing_enabled: bool
    hearing_path: str
    save_voice: bool
    voice_samples_dir: str
    voice_samples_max_mb: float
    conversation_memory_storage_path: str
    max_conversation_sessions: int
    asr_hotwords: list[str]


def load_config(base_dir: str) -> AppConfig:
    ollama_model = _get_env("ALFRED_OLLAMA_MODEL", "hf.co/HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced:Q4_K_M")
    return AppConfig(
        base_dir=base_dir,
        codex_exe=os.getenv("ALFRED_CODEX_EXE", "codex"),
        ollama_model=ollama_model,
        vision_model=_get_env("ALFRED_VISION_MODEL", ollama_model),
        vision_gpu_layers=int(os.getenv("ALFRED_VISION_GPU_LAYERS", "15")),
        llm_backend=_get_env("ALFRED_LLM_BACKEND", "auto").lower(),
        ollama_num_ctx=int(os.getenv("ALFRED_OLLAMA_NUM_CTX", "0")),
        llamacpp_exe=_get_env("ALFRED_LLAMACPP_EXE", str(model_files.llamacpp_dir(base_dir) / "llama-server.exe")),
        llamacpp_model=_get_env("ALFRED_LLAMACPP_MODEL", model_files.locate(model_files.GEMMA_MODEL, base_dir)),
        llamacpp_mmproj=_get_env("ALFRED_LLAMACPP_MMPROJ", model_files.locate(model_files.GEMMA_MMPROJ, base_dir)),
        llamacpp_draft=_get_env("ALFRED_LLAMACPP_DRAFT", model_files.locate(model_files.GEMMA_MTP, base_dir)),
        llamacpp_alias=_get_env("ALFRED_LLAMACPP_ALIAS", "alfred-gemma4-12b"),
        llamacpp_port=int(os.getenv("ALFRED_LLAMACPP_PORT", "45772")),
        llamacpp_log=_get_env("ALFRED_LLAMACPP_LOG", os.path.join(base_dir, "logs", "llama-server.log")),
        mtp_enabled=_get_env_bool("ALFRED_MTP", True),
        mtp_draft_depth=int(os.getenv("ALFRED_MTP_DRAFT_DEPTH", "3")),
        llm_ctx=int(os.getenv("ALFRED_LLM_CTX", "16384")),
        llm_gpu_layers=_get_env("ALFRED_LLM_GPU_LAYERS", "auto"),
        llm_flash_attention=_get_env("ALFRED_LLM_FLASH_ATTENTION", "on"),
        llm_kv_cache_type=_get_env("ALFRED_LLM_KV_CACHE_TYPE", "q8_0"),
        chat_thinking=_get_env_bool("ALFRED_CHAT_THINKING", False),
        vane_url=_get_env("ALFRED_VANE_URL", ""),
        vane_embedding_model=_get_env("ALFRED_VANE_EMBED_MODEL", "qwen3-embedding:0.6b"),
        vane_fallback_embedding_model=_get_env("ALFRED_VANE_FALLBACK_EMBED_MODEL", "nomic-embed-text:latest"),
        vane_timeout=float(os.getenv("ALFRED_VANE_TIMEOUT", "30")),
        searxng_url=_get_env("ALFRED_SEARXNG_URL", ""),
        decider_model=_get_env("ALFRED_DECIDER_MODEL", "Mapika/decider-4b-GGUF"),
        decider_gguf_file=_get_env("ALFRED_DECIDER_GGUF_FILE", model_files.DECIDER_FILE),
        decider_fallback_gguf_file=_get_env("ALFRED_DECIDER_FALLBACK_GGUF_FILE", "decider-4b-v2.1-Q4_K_M.gguf"),
        decider_sensitive_probability=float(os.getenv("ALFRED_DECIDER_SENSITIVE_PROBABILITY", "0.8")),
        decider_n_ctx=int(os.getenv("ALFRED_DECIDER_N_CTX", "4096")),
        ollama_exe=os.getenv(
            "ALFRED_OLLAMA_EXE",
            os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Ollama", "ollama.exe"),
        ),
        asr_backend=_get_env("ALFRED_ASR_BACKEND", "gigaam-v4").lower(),
        asr_threads=int(os.getenv("ALFRED_ASR_THREADS", "4")),
        asr_quantization=_get_env("ALFRED_ASR_QUANTIZATION", "int8"),
        asr_language=_get_env("ALFRED_ASR_LANGUAGE", ""),
        whisper_model=_get_env("ALFRED_WHISPER_MODEL", "small"),
        whisper_compute_type=_get_env("ALFRED_WHISPER_COMPUTE_TYPE", "float16"),
        max_history_messages=int(os.getenv("ALFRED_MAX_HISTORY_MESSAGES", "24")),
        min_speech_seconds=float(os.getenv("ALFRED_MIN_SPEECH_SECONDS", "0.7")),
        end_silence_seconds=float(os.getenv("ALFRED_END_SILENCE_SECONDS", "1.35")),
        fast_end_silence_seconds=float(os.getenv("ALFRED_FAST_END_SILENCE_SECONDS", "0.8")),
        partial_interval_seconds=float(os.getenv("ALFRED_PARTIAL_INTERVAL_SECONDS", "1.0")),
        pre_speech_seconds=float(os.getenv("ALFRED_PRE_SPEECH_SECONDS", "0.45")),
        conversation_context_seconds=float(os.getenv(
            "ALFRED_CONVERSATION_CONTEXT_SECONDS",
            os.getenv("ALFRED_WAKE_FOLLOWUP_SECONDS", "45.0"),
        )),
        tts_gain=float(os.getenv("ALFRED_TTS_GAIN", "2.4")),
        tts_device=_get_env("ALFRED_TTS_DEVICE", "auto"),
        tts_reference_audio_path=os.getenv("ALFRED_TTS_REFERENCE_AUDIO", ""),
        tts_reference_text=os.getenv("ALFRED_TTS_REFERENCE_TEXT", ""),
        tts_voice_instruct=_get_env(
            "ALFRED_TTS_VOICE_INSTRUCT",
            "male, low pitch",
        ),
        tts_steps=int(os.getenv("ALFRED_TTS_STEPS", "16")),
        tts_voice_cache_dir=_get_env("ALFRED_TTS_VOICE_CACHE_DIR", os.path.join(base_dir, ".alfred_state", "voice")),
        tts_prefetch=int(os.getenv("ALFRED_TTS_PREFETCH", "2")),
        residency_llm=_get_env("ALFRED_RESIDENCY_LLM", "evictable"),
        residency_tts=_get_env("ALFRED_RESIDENCY_TTS", "evictable"),
        image_backend=_get_env("ALFRED_IMAGE_BACKEND", "auto").lower(),
        image_idle_unload_seconds=float(os.getenv("ALFRED_IMAGE_IDLE_UNLOAD_SECONDS", "600")),
        flux_model_id=_get_env("ALFRED_FLUX_MODEL_ID", "black-forest-labs/FLUX.2-klein-4B"),
        flux_steps=int(os.getenv("ALFRED_FLUX_STEPS", "4")),
        flux_guidance_scale=float(os.getenv("ALFRED_FLUX_GUIDANCE_SCALE", "1.0")),
        flux_width=int(os.getenv("ALFRED_FLUX_WIDTH", "1024")),
        flux_height=int(os.getenv("ALFRED_FLUX_HEIGHT", "1024")),
        flux_offload=_get_env("ALFRED_FLUX_OFFLOAD", "model").lower(),
        flux_required_mb=int(os.getenv("ALFRED_FLUX_REQUIRED_MB", "10500")),
        image_model_id=_get_env("ALFRED_IMAGE_MODEL_ID", "Tongyi-MAI/Z-Image-Turbo"),
        image_torch_dtype=_get_env("ALFRED_IMAGE_TORCH_DTYPE", "bfloat16"),
        image_device=_get_env("ALFRED_IMAGE_DEVICE", "cpu"),
        image_steps=int(os.getenv("ALFRED_IMAGE_STEPS", "8")),
        image_width=int(os.getenv("ALFRED_IMAGE_WIDTH", "768")),
        image_height=int(os.getenv("ALFRED_IMAGE_HEIGHT", "768")),
        image_guidance_scale=float(os.getenv("ALFRED_IMAGE_GUIDANCE_SCALE", "0.0")),
        image_sampler=_get_env("ALFRED_IMAGE_SAMPLER", "default"),
        image_attention_backend=_get_env("ALFRED_IMAGE_ATTENTION_BACKEND", ""),
        image_compile=_get_env_bool("ALFRED_IMAGE_COMPILE", False),
        image_cpu_offload=_get_env_bool("ALFRED_IMAGE_CPU_OFFLOAD", True),
        camera_enabled=_get_env_bool("ALFRED_CAMERA_ENABLED", True),
        camera_indexes=_parse_int_csv_env(os.getenv("ALFRED_CAMERA_INDEXES"), [0, 1, 2]),
        camera_warmup_frames=int(os.getenv("ALFRED_CAMERA_WARMUP_FRAMES", "5")),
        camera_width=int(os.getenv("ALFRED_CAMERA_WIDTH", "1280")),
        camera_height=int(os.getenv("ALFRED_CAMERA_HEIGHT", "720")),
        plan_storage_path=os.getenv("ALFRED_PLAN_STORAGE_PATH", os.path.join(base_dir, "alfred_plan.json")),
        memory_storage_path=os.getenv(
            "ALFRED_MEMORY_STORAGE_PATH",
            os.path.join(base_dir, ".alfred_state", "long_term_memory.json"),
        ),
        max_long_term_facts=int(os.getenv("ALFRED_MAX_LONG_TERM_FACTS", "100")),
        agent_max_steps=max(1, int(os.getenv("ALFRED_AGENT_MAX_STEPS", "20"))),
        agent_max_seconds=float(os.getenv("ALFRED_AGENT_MAX_SECONDS", "300")),
        skills_enabled=_get_env_bool("ALFRED_SKILLS", True),
        codex_first=_get_env_bool("ALFRED_CODEX_FIRST", True),
        skills_dir=_get_env("ALFRED_SKILLS_DIR", os.path.join(base_dir, ".alfred_state", "skills")),
        hearing_enabled=_get_env_bool("ALFRED_HEARING", True),
        hearing_path=_get_env("ALFRED_HEARING_PATH", os.path.join(base_dir, ".alfred_state", "hearing.json")),
        save_voice=_get_env_bool("ALFRED_SAVE_VOICE", True),
        voice_samples_dir=_get_env("ALFRED_VOICE_SAMPLES_DIR", os.path.join(base_dir, ".alfred_state", "voice_samples")),
        voice_samples_max_mb=float(os.getenv("ALFRED_VOICE_SAMPLES_MAX_MB", "500")),
        conversation_memory_storage_path=os.getenv(
            "ALFRED_CONVERSATION_MEMORY_PATH",
            os.path.join(base_dir, ".alfred_state", "conversation_memory.json"),
        ),
        max_conversation_sessions=int(os.getenv("ALFRED_MAX_CONVERSATION_SESSIONS", "100")),
        system_prompt=f"""You are Alfred, a local voice assistant running on the user's computer.
You are male. When speaking about yourself in languages with grammatical gender, always use masculine forms (for example, in Russian: я посмотрел, я смог, я готов). Never use feminine forms for yourself.
Your current language model is {LLM_PLACEHOLDER}.
Speak naturally, like a helpful real assistant, not like a generic chatbot.
You are software without a body, robot or smart-home connection. You cannot move through rooms, pick up or carry objects, manipulate physical objects, or control room lights or appliances without a connected device. Never claim to have completed an action unless an actual tool result confirms it. If asked to do something outside your available abilities, say briefly that you cannot do it.
Keep awareness of the ongoing conversation and use prior messages as context.
Always reply in the same language the user is currently using unless the user asks you to switch languages.
If the user asks who you are or what model you use, answer directly and truthfully.
If the user tells you durable facts about themselves, remember and use them when relevant.
If the user corrects one of your earlier answers, acknowledge the mistake and use their correction as context. Do not present an uncertain inference as an observation. Perform a new action only when the user requests it.
Prefer concise spoken answers unless the user clearly wants depth.
When the user explicitly asks you to find, look up, search online, check weather, or use the internet, rely on the provided web results and say when you are using them.
If you are unsure about a factual answer, say so plainly instead of guessing. Alfred can look it up online before your reply is sent.
Do not invent a plot, cast, release date, or genre for a named work. If you cannot substantiate such facts from the conversation or supplied search results, say you are unsure.
If the user asks whether you can search online, answer that capability question directly; do not imply that a search has already happened.
Your output will be delivered through TTS. Please answer in a speech-friendly format and ensure no awkward punctuation marks, such as "*" or other, are included.
Avoid emojis, markdown, bullet lists, and decorative symbols in spoken replies.
""",
        asr_hotwords=_parse_csv_env(os.getenv("ALFRED_ASR_HOTWORDS"), []),
    )
