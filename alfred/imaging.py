"""Image generation behind one interface, whatever pipeline a model needs."""

from __future__ import annotations

import gc
import threading
import time
from contextlib import nullcontext
from io import BytesIO
from typing import Protocol


class ImageBackend(Protocol):
    name: str
    required_mb: int

    def generate(self, prompt: str): ...

    def edit(self, prompt: str, source_paths: list[str]): ...

    def unload(self) -> None: ...


def fit_size(size: tuple[int, int], limit: tuple[int, int], multiple: int = 16) -> tuple[int, int]:
    """Scale down into ``limit``, keep the aspect ratio and round to what the VAE accepts."""
    scale = min(1.0, limit[0] / size[0], limit[1] / size[1])
    width, height = (max(64, round(value * scale / multiple) * multiple) for value in size)
    return width, height


class FluxKleinBackend:
    """FLUX.2 Klein 4B, distilled: text-to-image, editing and several reference images."""

    name = "flux2-klein"
    offload_modes = ("model", "sequential", "none")

    def __init__(self, model_id: str, *, width: int, height: int, steps: int = 4, guidance_scale: float = 1.0,
                 offload: str = "model", required_mb: int = 10500, allow_download: bool = False, seed: int | None = None):
        if offload not in self.offload_modes:
            raise ValueError(f"ALFRED_FLUX_OFFLOAD must be one of {', '.join(self.offload_modes)}, not {offload!r}")
        self.model_id = model_id
        self.width, self.height = fit_size((width, height), (2048, 2048))
        self.steps = steps
        self.guidance_scale = guidance_scale
        self.offload = offload
        self.required_mb = required_mb
        self.allow_download = allow_download
        self.seed = seed
        self._pipe = None

    def _pipeline(self):
        if self._pipe is None:
            import torch
            from diffusers import Flux2KleinPipeline

            if not torch.cuda.is_available():
                raise RuntimeError("FLUX.2 Klein needs an NVIDIA GPU")
            print(f"[IMAGE] Loading {self.model_id} (offload={self.offload})...")
            pipe = Flux2KleinPipeline.from_pretrained(
                self.model_id, torch_dtype=torch.bfloat16, local_files_only=not self.allow_download)
            if self.offload == "model":
                pipe.enable_model_cpu_offload()
            elif self.offload == "sequential":
                pipe.enable_sequential_cpu_offload()
            else:
                pipe.to("cuda")
            self._pipe = pipe
        return self._pipe

    def _run(self, prompt: str, width: int, height: int, **kwargs):
        import torch
        if self.seed is not None:
            kwargs["generator"] = torch.Generator("cpu").manual_seed(self.seed)
        return self._pipeline()(prompt=prompt, width=width, height=height, num_inference_steps=self.steps,
                                guidance_scale=self.guidance_scale, **kwargs).images[0]

    def generate(self, prompt: str):
        return self._run(prompt, self.width, self.height)

    def edit(self, prompt: str, source_paths: list[str]):
        from PIL import Image

        sources = []
        for path in source_paths:
            with Image.open(path) as source:
                image = source.convert("RGB")
            size = fit_size(image.size, (self.width, self.height))
            sources.append(image.resize(size, Image.Resampling.LANCZOS) if image.size != size else image)
        return self._run(prompt, *sources[0].size, image=sources)

    def unload(self) -> None:
        self._pipe = None


class ZImageBackend:
    """Z-Image-Turbo through the pipelines that ModelServices already manages."""

    name = "z-image"
    required_mb = 6000

    def __init__(self, services):
        self._services = services

    def generate(self, prompt: str):
        return self._open(self._services.generate_image_payload(prompt))

    def edit(self, prompt: str, source_paths: list[str]):
        return self._open(self._services.edit_image_payload(prompt, source_paths[0]))

    @staticmethod
    def _open(payload):
        from PIL import Image
        return Image.open(payload)

    def unload(self) -> None:
        self._services.unload_image_pipes()


class ImageService:
    """Runs one image job at a time with the GPU memory it needs, and falls back on failure."""

    def __init__(self, backends: list[ImageBackend], resources=None, idle_unload_seconds: float = 600.0):
        self.backends = backends
        self.resources = resources
        self.idle_unload_seconds = idle_unload_seconds
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None

    def generate(self, prompt: str) -> BytesIO:
        return self._run("generated.png", lambda backend: backend.generate(prompt))

    def edit(self, prompt: str, *source_paths: str) -> BytesIO:
        return self._run("edited.png", lambda backend: backend.edit(prompt, list(source_paths)))

    def _run(self, filename: str, job) -> BytesIO:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            error: Exception | None = None
            for backend in self.backends:
                started_at = time.perf_counter()
                try:
                    with self._memory_for(backend):
                        try:
                            image = job(backend)
                        finally:
                            # Cached blocks would keep the conversational models from coming back.
                            _free_gpu_cache()
                    print(f"[IMAGE] {backend.name} finished in {time.perf_counter() - started_at:.2f}s.")
                    self._unload_when_idle()
                    payload = BytesIO()
                    payload.name = filename
                    image.save(payload, "PNG")
                    payload.seek(0)
                    return payload
                except Exception as exc:
                    error = exc
                    print(f"[IMAGE] {backend.name} failed: {exc}")
                    backend.unload()
                    _free_gpu_cache()
            raise RuntimeError(f"No image model could complete the request: {error}") from error

    def _memory_for(self, backend: ImageBackend):
        if self.resources is None:
            return nullcontext()
        return self.resources.exclusive(f"image generation with {backend.name}", backend.required_mb)

    def _unload_when_idle(self) -> None:
        if self.idle_unload_seconds <= 0:
            return
        self._timer = threading.Timer(self.idle_unload_seconds, self._unload_all)
        self._timer.daemon = True
        self._timer.start()

    def _unload_all(self) -> None:
        with self._lock:
            for backend in self.backends:
                backend.unload()
            _free_gpu_cache()
        print("[IMAGE] Idle image models were removed from memory.")


def create_image_service(config, services, resources=None) -> ImageService:
    if config.image_backend not in {"auto", "flux", "zimage"}:
        raise ValueError(f"ALFRED_IMAGE_BACKEND must be auto, flux or zimage, not {config.image_backend!r}")
    backends: list[ImageBackend] = []
    if config.image_backend != "zimage":
        backends.append(FluxKleinBackend(
            config.flux_model_id, width=config.flux_width, height=config.flux_height, steps=config.flux_steps,
            guidance_scale=config.flux_guidance_scale, offload=config.flux_offload,
            required_mb=config.flux_required_mb,
        ))
    if config.image_backend != "flux":
        backends.append(ZImageBackend(services))
    return ImageService(backends, resources, config.image_idle_unload_seconds)


def _free_gpu_cache() -> None:
    import torch
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
