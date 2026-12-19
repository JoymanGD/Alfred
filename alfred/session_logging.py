"""Create a separate console log file for each Alfred process session."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import TextIO


def open_session_log(log_directory: str | os.PathLike[str]) -> tuple[Path, TextIO]:
    """Create and open a uniquely named, line-buffered session log."""
    directory = Path(log_directory).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    base_name = f"alfred_{timestamp}_{os.getpid()}"

    for suffix in range(1000):
        discriminator = "" if suffix == 0 else f"_{suffix}"
        path = directory / f"{base_name}{discriminator}.log"
        try:
            return path, path.open("x", encoding="utf-8", buffering=1)
        except FileExistsError:
            continue

    raise RuntimeError(f"Could not allocate a unique session log in {directory}")
