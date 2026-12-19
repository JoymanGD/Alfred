import gc
import threading
import time
from io import BytesIO

import torch
from faster_whisper import WhisperModel


class ModelServices:
    def __init__(self, config):
        self.config = config
        self._vad_model = None
        self._image_pipe = None
        self._image_edit_pipe = None
        self._asr_model = None
        self._resolved_image_device = None
        self._image_compile_fallback_used = False
        self._vad_lock = threading.Lock()
        self._image_lock = threading.Lock()
        self._asr_lock = threading.Lock()

    def _resolve_torch_dtype(self, dtype_name: str):
        normalized = dtype_name.strip().lower()
        dtype_map = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float8_e4m3fn": torch.float8_e4m3fn,
            "fp8": torch.float8_e4m3fn,
            "float8_e5m2": torch.float8_e5m2,
        }
        resolved = dtype_map.get(normalized)
        if resolved is None:
            raise RuntimeError(f"Unsupported image torch dtype: {dtype_name}")
        return resolved

    def get_vad_model(self):
        if self._vad_model is None:
            with self._vad_lock:
                if self._vad_model is None:
                    print("[VAD] Loading Silero VAD...")
                    self._vad_model, _ = torch.hub.load(
                        repo_or_dir="snakers4/silero-vad",
                        model="silero_vad",
                        force_reload=False,
                    )
                    print("[VAD] Silero VAD loaded.")
        return self._vad_model

    def _missing_image_dependency_message(self) -> str:
        return (
            "Image generation requires a Diffusers version with ZImagePipeline. Install it with "
            "`.venv\\Scripts\\python.exe -m pip install \"diffusers>=0.40,<0.41\" transformers accelerate safetensors`."
        )

    def _is_missing_image_dependency_error(self, error: Exception) -> bool:
        error_text = str(error).lower()
        return (
            "requires the transformers library" in error_text
            or "no module named 'transformers'" in error_text
            or 'no module named "transformers"' in error_text
            or "no module named 'diffusers'" in error_text
            or 'no module named "diffusers"' in error_text
        )

    def get_image_device(self) -> str:
        if self._resolved_image_device is not None:
            return self._resolved_image_device

        configured_device = self.config.image_device.strip() or "cpu"
        resolved_device = configured_device
        if configured_device.startswith("cuda") and not torch.cuda.is_available():
            print(
                "[ZIT] CUDA was requested for image generation, but this Torch build "
                "does not have CUDA available. Falling back to CPU."
            )
            resolved_device = "cpu"

        self._resolved_image_device = resolved_device
        return resolved_device

    def get_image_pipe(self, use_compile: bool | None = None):
        if self._image_pipe is None:
            with self._image_lock:
                if self._image_pipe is None:
                    try:
                        from diffusers import (
                            FlowMatchEulerDiscreteScheduler,
                            ZImagePipeline,
                        )
                    except ImportError as e:
                        raise RuntimeError(self._missing_image_dependency_message()) from e
                    image_device = self.get_image_device()
                    compile_enabled = (
                        self.config.image_compile if use_compile is None else use_compile
                    )
                    print("[ZIT] Loading image pipeline...")
                    pipe_kwargs = {"low_cpu_mem_usage": False}
                    if image_device.startswith("cuda"):
                        pipe_kwargs["torch_dtype"] = self._resolve_torch_dtype(
                            self.config.image_torch_dtype
                        )
                    try:
                        image_pipe = ZImagePipeline.from_pretrained(
                            self.config.image_model_id,
                            **pipe_kwargs,
                        )
                    except Exception as e:
                        if self._is_missing_image_dependency_error(e):
                            raise RuntimeError(self._missing_image_dependency_message()) from e
                        raise
                    if self.config.image_sampler.lower() in {"euler_a", "euler-a", "euler a"}:
                        image_pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
                            image_pipe.scheduler.config,
                            stochastic_sampling=True,
                        )
                        print("[ZIT] Sampler set to Euler a compatible mode.")
                    cpu_offload = image_device.startswith("cuda") and self.config.image_cpu_offload
                    if cpu_offload:
                        image_pipe.enable_model_cpu_offload()
                        print("[ZIT] CPU offload enabled to reserve GPU memory for voice synthesis.")
                    else:
                        image_pipe.to(image_device)
                    if image_device.startswith("cuda") and self.config.image_attention_backend:
                        try:
                            image_pipe.transformer.set_attention_backend(
                                self.config.image_attention_backend
                            )
                            print(
                                "[ZIT] Attention backend set to "
                                f"{self.config.image_attention_backend}."
                            )
                        except Exception as e:
                            print(f"[ZIT] Failed to set attention backend: {e}")
                    if image_device.startswith("cuda") and compile_enabled and not cpu_offload:
                        try:
                            image_pipe.transformer.compile()
                            print("[ZIT] Transformer compile enabled.")
                        except Exception as e:
                            print(f"[ZIT] Transformer compile failed: {e}")
                    if cpu_offload and compile_enabled:
                        print("[ZIT] Transformer compile disabled while CPU offload is enabled.")
                    self._image_pipe = image_pipe
                    print(
                        f"[ZIT] Image pipeline loaded on {image_device} "
                        f"(model={self.config.image_model_id}, dtype={self.config.image_torch_dtype})."
                    )
        return self._image_pipe

    def warmup_image_pipe(self):
        try:
            return self.get_image_pipe()
        except RuntimeError as exc:
            if not self.get_image_device().startswith("cuda") or "out of memory" not in str(exc).lower():
                raise
            print(f"[ZIT] CUDA memory is insufficient for the image model: {exc}. Loading it on CPU.")
            self._image_pipe = None
            self._image_edit_pipe = None
            self._resolved_image_device = "cpu"
            gc.collect()
            torch.cuda.empty_cache()
            return self.get_image_pipe(use_compile=False)

    def get_image_edit_pipe(self):
        image_pipe = self.warmup_image_pipe()
        if self._image_edit_pipe is None:
            with self._image_lock:
                if self._image_edit_pipe is None:
                    try:
                        from diffusers import ZImageImg2ImgPipeline
                    except ImportError as exc:
                        raise RuntimeError(self._missing_image_dependency_message()) from exc
                    self._image_edit_pipe = ZImageImg2ImgPipeline.from_pipe(image_pipe)
                    print("[ZIT] Image-to-image pipeline ready using the loaded model.")
        return self._image_edit_pipe

    def get_asr_model(self):
        if self._asr_model is None:
            with self._asr_lock:
                if self._asr_model is None:
                    print(f"[ASR] Loading Whisper model: {self.config.whisper_model}...")
                    try:
                        self._asr_model = WhisperModel(
                            self.config.whisper_model,
                            device="cuda",
                            compute_type=self.config.whisper_compute_type,
                        )
                    except (RuntimeError, ValueError) as exc:
                        print(f"[ASR] CUDA load failed: {exc}. Loading Whisper on CPU.")
                        self._asr_model = WhisperModel(
                            self.config.whisper_model,
                            device="cpu",
                            compute_type="int8",
                        )
                    print("[ASR] Whisper loaded.")
        return self._asr_model

    def generate_image_payload(self, prompt: str):
        image_pipe = self.warmup_image_pipe()
        started_at = time.perf_counter()
        try:
            img = image_pipe(
                prompt,
                width=self.config.image_width,
                height=self.config.image_height,
                num_inference_steps=self.config.image_steps,
                guidance_scale=self.config.image_guidance_scale,
            ).images[0]
        except Exception as e:
            error_text = str(e).lower()
            if (
                self.config.image_compile
                and not self._image_compile_fallback_used
                and "triton" in error_text
            ):
                print("[ZIT] Compile path failed due to Triton. Retrying without compile.")
                self._image_compile_fallback_used = True
                with self._image_lock:
                    self._image_pipe = None
                image_pipe = self.get_image_pipe(use_compile=False)
                started_at = time.perf_counter()
                img = image_pipe(
                    prompt,
                    width=self.config.image_width,
                    height=self.config.image_height,
                    num_inference_steps=self.config.image_steps,
                    guidance_scale=self.config.image_guidance_scale,
                ).images[0]
            else:
                raise
        elapsed = time.perf_counter() - started_at
        print(
            f"[ZIT] Image generation finished in {elapsed:.2f}s "
            f"(steps={self.config.image_steps}, size={self.config.image_width}x{self.config.image_height}, "
            f"cfg={self.config.image_guidance_scale}, sampler={self.config.image_sampler}, "
            f"device={self.get_image_device()})."
        )
        bio = BytesIO()
        bio.name = "generated.png"
        img.save(bio, "PNG")
        bio.seek(0)
        return bio

    def edit_image_payload(self, prompt: str, source_path: str):
        from PIL import Image

        with Image.open(source_path) as source:
            source.load()
            initial_image = source.convert("RGB")
        initial_image.thumbnail((self.config.image_width, self.config.image_height), Image.Resampling.LANCZOS)
        target_size = tuple(max(64, round(dimension / 16) * 16) for dimension in initial_image.size)
        if initial_image.size != target_size:
            initial_image = initial_image.resize(target_size, Image.Resampling.LANCZOS)

        image_pipe = self.get_image_edit_pipe()
        started_at = time.perf_counter()
        result = image_pipe(
            prompt,
            image=initial_image,
            strength=0.6,
            num_inference_steps=self.config.image_steps,
            guidance_scale=self.config.image_guidance_scale,
        ).images[0]
        print(f"[ZIT] Image-to-image finished in {time.perf_counter() - started_at:.2f}s ")
        payload = BytesIO()
        payload.name = "edited.png"
        result.save(payload, "PNG")
        payload.seek(0)
        return payload
