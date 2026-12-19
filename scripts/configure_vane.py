"""Register Alfred's llama.cpp server in the local Vane, so web answers use the model that is already loaded.

Run it once while Vane is running. Repeating it changes nothing.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alfred.config import load_config
from alfred.runtime import fetch_json


def register(vane_url: str, server_url: str, fetch=fetch_json) -> bool:
    """Add the provider. Returns False if Vane already has it."""
    providers = fetch(f"{vane_url}/api/config", timeout=15)["values"]["modelProviders"]
    if any(provider.get("type") == "lmstudio"
           and str((provider.get("config") or {}).get("baseURL", "")).rstrip("/") == server_url
           for provider in providers):
        return False
    # Vane's LM Studio provider speaks the OpenAI protocol that llama-server implements.
    fetch(f"{vane_url}/api/providers", method="POST", timeout=15, payload={
        "type": "lmstudio", "name": "Alfred llama.cpp", "config": {"baseURL": server_url}})
    return True


def main() -> int:
    config = load_config(str(ROOT))
    vane_url = (config.vane_url or "http://127.0.0.1:3000").rstrip("/")
    server_url = f"http://127.0.0.1:{config.llamacpp_port}"
    try:
        added = register(vane_url, server_url)
    except Exception as exc:
        print(f"[VANE] Could not configure {vane_url}: {exc}. Start it with scripts\\start_vane.bat first.")
        return 1
    print(f"[VANE] {'Added' if added else 'Already configured'}: {server_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
