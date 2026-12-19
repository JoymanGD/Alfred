"""Download and verify the Alfred 2.0 models. Nothing is loaded into a GPU here.

    setup_models.bat                          install what is missing
    setup_models.bat --check                  only show what is installed
    setup_models.bat --only llm asr           install some of the components
    setup_models.bat --only llm --cuda 12.4   use the llama.cpp build for older drivers
    setup_models.bat --only wakeword          optional wake word detector for the knock listener
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alfred import model_files
from alfred.asr import GIGAAM_MODELS
from alfred.model_files import PinnedFile, PinnedRepo

EMBEDDING_MODEL = "qwen3-embedding:0.6b"
FLUX_REPO = "black-forest-labs/FLUX.2-klein-4B"
CHUNK = 1 << 20


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def download(file: PinnedFile, folder: Path, opener=urllib.request.urlopen) -> Path:
    """Fetch a pinned file with resume. The final name appears only after the hash matches."""
    target = folder / file.name
    if target.is_file():
        return target
    folder.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    have = partial.stat().st_size if partial.is_file() else 0
    if file.size and shutil.disk_usage(folder).free < file.size - have + (1 << 30):
        raise RuntimeError(f"Not enough free space in {folder} for {file.name} ({file.size / 1e9:.1f} GB)")
    if not file.size or have < file.size:
        request = urllib.request.Request(file.url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with opener(request, timeout=60) as response:
                resumed = have and response.status == 206
                total = int(response.headers.get("Content-Length") or 0) + (have if resumed else 0)
                done = have if resumed else 0
                shown = -1
                with open(partial, "ab" if resumed else "wb") as handle:
                    while block := response.read(CHUNK):
                        handle.write(block)
                        done += len(block)
                        percent = done * 100 // total if total else 0
                        if percent != shown:
                            shown = percent
                            print(f"\r[MODELS] {file.name}: {percent}%", end="", flush=True)
            print()
        except urllib.error.HTTPError as exc:
            if exc.code != 416:  # the partial file is already complete
                raise
    actual = sha256_of(partial)
    if actual != file.sha256:
        partial.unlink()
        raise RuntimeError(f"{file.name} is corrupted or was changed: sha256 {actual}, expected {file.sha256}")
    os.replace(partial, target)
    return target


def extract_server(archives: list[Path], target: Path) -> None:
    """Unpack into a temporary folder first, so a broken archive never leaves half an installation."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        unpacked = Path(temporary) / "unpacked"
        for archive in archives:
            with zipfile.ZipFile(archive) as bundle:
                for member in bundle.namelist():
                    if not (unpacked / member).resolve().is_relative_to(unpacked.resolve()):
                        raise RuntimeError(f"Unsafe path in {archive.name}: {member}")
                bundle.extractall(unpacked)
        server = next(unpacked.rglob("llama-server.exe"), None)
        if server is None:
            raise RuntimeError("llama-server.exe was not found in the archive")
        for library in unpacked.rglob("*.dll"):
            if library.parent != server.parent:
                shutil.move(str(library), server.parent / library.name)
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(server.parent), target)


def setup_llm(args) -> None:
    for file in (model_files.GEMMA_MODEL, model_files.GEMMA_MMPROJ, model_files.GEMMA_MTP):
        installed = Path(model_files.locate(file, str(ROOT)))
        if installed.is_file():
            shared = " (shared with Ollama)" if installed.name.startswith("sha256-") else ""
            print(f"[MODELS] {file.name} is installed{shared}.")
        else:
            download(file, model_files.models_dir(str(ROOT)))
    target = model_files.llamacpp_dir(str(ROOT))
    marker = target / "cuda.txt"
    if (target / "llama-server.exe").is_file() and marker.is_file() and marker.read_text() == args.cuda:
        print(f"[MODELS] llama.cpp {model_files.LLAMACPP_BUILD} for CUDA {args.cuda} is installed.")
        return
    downloads = target.parent / "downloads"
    archives = [download(file, downloads) for file in model_files.LLAMACPP_ARCHIVES[args.cuda]]
    extract_server(archives, target)
    marker.write_text(args.cuda)
    shutil.rmtree(downloads)


def verify_against_hub(repo: PinnedRepo, folder: Path) -> None:
    """Compare downloaded weights with the hashes Hugging Face records for this exact revision."""
    from huggingface_hub import HfApi

    for entry in HfApi().model_info(repo.repo_id, revision=repo.revision, files_metadata=True).siblings or []:
        path = folder / entry.rfilename
        if entry.lfs and path.is_file():
            actual = sha256_of(path)
            if actual != entry.lfs.sha256:
                raise RuntimeError(f"{path} is corrupted: sha256 {actual}, expected {entry.lfs.sha256}. "
                                   "Delete it and run the setup again.")


def setup_decider(args) -> None:
    from huggingface_hub import hf_hub_download

    repo = model_files.DECIDER
    for name in model_files.DECIDER_SIDE_FILES:
        hf_hub_download(repo.repo_id, name, revision=repo.revision)
    path = Path(hf_hub_download(repo.repo_id, model_files.DECIDER_FILE, revision=repo.revision))
    if sha256_of(path) != model_files.DECIDER_SHA256:
        raise RuntimeError(f"{path} is corrupted. Delete it and run the setup again.")


def setup_asr(args) -> None:
    from onnx_asr.model_specs import create_asr_resolver

    for name in args.asr_models:
        repo = model_files.GIGAAM[name]
        print(f"[MODELS] Downloading {repo.repo_id}...")
        resolver = create_asr_resolver(GIGAAM_MODELS[name], revision=repo.revision)
        files = resolver.resolve_model(quantization="int8")
        verify_against_hub(repo, Path(next(iter(files.values()))).parent)


def setup_embeddings(args) -> None:
    from alfred.config import load_config
    from alfred.runtime import ensure_ollama_running

    ollama_exe = load_config(str(ROOT)).ollama_exe
    ensure_ollama_running(ollama_exe)
    subprocess.run([ollama_exe, "pull", EMBEDDING_MODEL], check=True)


def setup_image(args) -> None:
    from huggingface_hub import snapshot_download

    # The repository root also holds a single-file checkpoint with the same weights, which is not needed.
    snapshot_download(FLUX_REPO, allow_patterns=[
        "model_index.json", "LICENSE.md", "scheduler/*", "text_encoder/*", "tokenizer/*", "transformer/*", "vae/*"])


def setup_wakeword(args) -> None:
    for file in model_files.WAKEWORD_FILES:
        download(file, model_files.models_dir(str(ROOT)) / "wakeword")
    # The knock listener runs in the system Python, which start_knock_listener.bat looks for here.
    python = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python" / "Python311" / "python.exe"
    subprocess.run([str(python) if python.is_file() else "python", "-m", "pip", "install", "openwakeword==0.6.0"],
                   check=True)
    print("[MODELS] To use it: setx ALFRED_KNOCK_BACKEND hybrid, then restart the knock listener.")


SETUPS = {"llm": setup_llm, "decider": setup_decider, "asr": setup_asr, "embeddings": setup_embeddings,
          "image": setup_image, "wakeword": setup_wakeword}
OPTIONAL = {"wakeword"}


def check() -> dict[str, bool]:
    """Look for installed files without the network."""
    from huggingface_hub import try_to_load_from_cache

    def cached(repo: str, name: str, revision: str | None = None) -> bool:
        return isinstance(try_to_load_from_cache(repo, name, revision=revision), str)

    def installed(file: PinnedFile) -> bool:
        return Path(model_files.locate(file, str(ROOT))).is_file()

    manifests = Path(os.getenv("OLLAMA_MODELS") or Path.home() / ".ollama" / "models") / "manifests"
    name, tag = EMBEDDING_MODEL.split(":")
    gigaam = model_files.GIGAAM["gigaam-v4"]
    return {
        "Gemma 4 12B": installed(model_files.GEMMA_MODEL),
        "Gemma 4 vision projector": installed(model_files.GEMMA_MMPROJ),
        "Gemma 4 MTP draft": installed(model_files.GEMMA_MTP),
        f"llama.cpp {model_files.LLAMACPP_BUILD}":
            (model_files.llamacpp_dir(str(ROOT)) / "llama-server.exe").is_file(),
        "Decider v3": cached(model_files.DECIDER.repo_id, model_files.DECIDER_FILE, model_files.DECIDER.revision),
        "GigaAM v4": cached(gigaam.repo_id, "v4_rnnt_e2e_vocab.txt", gigaam.revision),
        EMBEDDING_MODEL: (manifests / "registry.ollama.ai" / "library" / name / tag).is_file(),
        "FLUX.2 Klein 4B": cached(FLUX_REPO, "model_index.json"),
        "Wake word detector (optional)":
            all((model_files.models_dir(str(ROOT)) / "wakeword" / file.name).is_file()
                for file in model_files.WAKEWORD_FILES),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="show what is installed and exit")
    parser.add_argument("--only", nargs="+", choices=SETUPS, default=[name for name in SETUPS if name not in OPTIONAL])
    parser.add_argument("--cuda", choices=model_files.LLAMACPP_ARCHIVES, default="13.5")
    parser.add_argument("--asr-models", nargs="+", choices=GIGAAM_MODELS, default=["gigaam-v4"])
    args = parser.parse_args()
    failed = []
    if not args.check:
        for name in args.only:
            print(f"[MODELS] Setting up: {name}")
            try:
                SETUPS[name](args)
            except Exception as exc:
                failed.append(name)
                print(f"[MODELS] {name} failed: {exc}")
    for name, installed in check().items():
        print(f"  {'installed' if installed else 'missing  '}  {name}")
    if failed:
        print(f"[MODELS] Not completed: {', '.join(failed)}. Run again to continue; "
              "until then Alfred uses the models that were installed before.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
