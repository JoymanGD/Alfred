"""File helpers shared by Alfred's stores."""

import os
import time


def replace_file(source, destination, attempts: int = 10, delay: float = 0.05) -> None:
    """Like ``os.replace``, but waits while another process briefly holds the destination open on Windows."""
    for attempt in range(attempts):
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay)
