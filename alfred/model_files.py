"""Pinned model files: where they live and what they must contain.

Alfred only reads this list. ``scripts/setup_models.py`` downloads the files.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PinnedFile:
    name: str
    url: str
    sha256: str
    size: int = 0


@dataclass(frozen=True)
class PinnedRepo:
    """A Hugging Face repository at one revision. Its files are checked against the Hub's own hashes."""

    repo_id: str
    revision: str


_GEMMA = ("https://huggingface.co/HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced/resolve/"
          "ae8045ac2bd216293ca49a3065da2c942dde4b68/")
GEMMA_MODEL = PinnedFile(
    "Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf",
    _GEMMA + "Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf",
    "59656d7494d6376ca97e9e20b64ea2e16cd97f12ec6d47bfccba91cb785b5134", 7_381_381_760)
GEMMA_MMPROJ = PinnedFile(
    "mmproj-Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-BF16.gguf",
    _GEMMA + "mmproj-Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-BF16.gguf",
    "b59e815479b7e5f0665bd29e6784c104a368092bcbc63120148c606f9276ab8e", 175_115_264)
GEMMA_MTP = PinnedFile(
    "mtp-gemma-4-12B-it.gguf", _GEMMA + "mtp-gemma-4-12B-it.gguf",
    "c50c91c35f04903815b2e8930cbb8c8c5bee0e1aa00748c30a7b8ff05d2310b4", 253_707_328)

LLAMACPP_BUILD = "b13523"
_LLAMACPP = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMACPP_BUILD}/"
# The 13.x build targets Blackwell natively. The 12.4 build is there for older drivers.
LLAMACPP_ARCHIVES = {
    "13.5": (
        PinnedFile(f"llama-{LLAMACPP_BUILD}-bin-win-cuda-13.5-x64.zip",
                   _LLAMACPP + f"llama-{LLAMACPP_BUILD}-bin-win-cuda-13.5-x64.zip",
                   "b05769cd70530d0181522bca93443e9b4350940518566c101f8297ef23830ab1"),
        PinnedFile("cudart-llama-bin-win-cuda-13.5-x64.zip", _LLAMACPP + "cudart-llama-bin-win-cuda-13.5-x64.zip",
                   "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba"),
    ),
    "12.4": (
        PinnedFile(f"llama-{LLAMACPP_BUILD}-bin-win-cuda-12.4-x64.zip",
                   _LLAMACPP + f"llama-{LLAMACPP_BUILD}-bin-win-cuda-12.4-x64.zip",
                   "a61637ba20b76c02e886e2a3de5c53751730c07c4f94139c01a2b0243c768e56"),
        PinnedFile("cudart-llama-bin-win-cuda-12.4-x64.zip", _LLAMACPP + "cudart-llama-bin-win-cuda-12.4-x64.zip",
                   "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6"),
    ),
}

DECIDER = PinnedRepo("Mapika/decider-4b-GGUF", "d3a78581751d518bbfa9e871a6d84059554d53c5")
DECIDER_FILE = "decider-4b-v3-Q4_K_M.gguf"
DECIDER_SHA256 = "fc6e32a39ca74a4201f7a7b2393bde16b83b7c26957465f257ca75c5c3fc3b3a"
DECIDER_SIDE_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "decider_config.json")

GIGAAM = {
    "gigaam-v4": PinnedRepo("istupakov/gigaam-v4-onnx", "ca06ac6f19de8e321a12e6a7804fc0975a04d293"),
    "gigaam-multilingual": PinnedRepo("istupakov/gigaam-multilingual-v2-onnx",
                                      "0e92fa547f4432217d92cbe3540dd909b8a7f98b"),
}

_WAKEWORD_FEATURES = "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/"
# The community model reacts to the English name "Alfred". The other two are shared by all openWakeWord models.
WAKEWORD_FILES = (
    PinnedFile("alfred.onnx",
               "https://raw.githubusercontent.com/fwartner/home-assistant-wakewords-collection/"
               "996a0d75f7cc227f6867f9007fa6020920ee3dac/en/alfred/alfred.onnx",
               "6b67237ff9da3bf00cb443438503ef842655263b62323f7da48e3f7c2e81940e", 205_645),
    PinnedFile("melspectrogram.onnx", _WAKEWORD_FEATURES + "melspectrogram.onnx",
               "ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f", 1_087_958),
    PinnedFile("embedding_model.onnx", _WAKEWORD_FEATURES + "embedding_model.onnx",
               "70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f", 1_326_578),
)


def models_dir(base_dir: str) -> Path:
    return Path(os.getenv("ALFRED_MODELS_DIR") or Path(base_dir) / ".local_services" / "models")


def llamacpp_dir(base_dir: str) -> Path:
    return Path(base_dir) / ".local_services" / "llama.cpp" / LLAMACPP_BUILD


def ollama_blob(sha256: str) -> Path:
    """Ollama stores files by hash, so weights it already has need no second copy."""
    root = os.getenv("OLLAMA_MODELS") or Path.home() / ".ollama" / "models"
    return Path(root) / "blobs" / f"sha256-{sha256}"


def locate(file: PinnedFile, base_dir: str) -> str:
    """Path of an installed file, or the path where the setup script will put it."""
    local = models_dir(base_dir) / file.name
    blob = ollama_blob(file.sha256)
    return str(blob if not local.is_file() and blob.is_file() else local)
