"""What is on the computer right now: folders, programs, windows and time.

The planner reads this before its first step, so a request that names things vaguely, or not at
all, can be understood without asking. Everything is read from the system; nothing is listed here.
"""

from __future__ import annotations

import ctypes
import os
import time
import winreg
from ctypes import wintypes
from datetime import datetime
from pathlib import Path

from alfred.browser_window import browser_programs, is_browser

MAX_ENTRIES = 80
MAX_APPS = 400
MAX_WINDOWS = 25
# Names under which Windows stores the folders, which may lie on another drive or in OneDrive.
_KNOWN_FOLDERS = {
    "desktop": "Desktop", "documents": "Personal", "downloads": "{374DE290-123F-4565-9164-39C4925E467B}",
    "pictures": "My Pictures", "music": "My Music", "videos": "My Video",
}


def user_folders() -> dict[str, Path]:
    folders = {}
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders") as key:
            for name, value in _KNOWN_FOLDERS.items():
                try:
                    path = Path(os.path.expandvars(winreg.QueryValueEx(key, value)[0]))
                except OSError:
                    continue
                if path.is_dir():
                    folders[name] = path
    except OSError:
        pass
    return folders


def _entries(folder: Path, limit: int = MAX_ENTRIES) -> list[str]:
    """Names in a folder, the most recently changed first. Folders end with a backslash."""
    found = []
    try:
        with os.scandir(folder) as items:
            for item in items:
                try:
                    if not item.name.startswith((".", "~$")) and item.name.casefold() != "desktop.ini":
                        found.append((item.stat().st_mtime, item.name + ("\\" if item.is_dir() else "")))
                except OSError:
                    continue
    except OSError:
        return []
    return [name for _, name in sorted(found, reverse=True)[:limit]]


def open_windows() -> list[dict]:
    """Visible windows from front to back; the first one is most likely what the user is looking at."""
    user32, kernel32 = ctypes.WinDLL("user32"), ctypes.WinDLL("kernel32")
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
    windows, browsers = [], browser_programs()

    def visit(handle, _):
        length = user32.GetWindowTextLengthW(handle)
        if user32.IsWindowVisible(handle) and length:
            title = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(handle, title, length + 1)
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(handle, ctypes.byref(pid))
            process = kernel32.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
            if process:
                path, size = ctypes.create_unicode_buffer(1024), wintypes.DWORD(1024)
                if kernel32.QueryFullProcessImageNameW(process, 0, path, ctypes.byref(size)):
                    windows.append({"pid": pid.value, "name": Path(path.value).stem, "title": title.value[:120],
                                    **({"browser_window": handle} if is_browser(path.value, browsers) else {})})
                kernel32.CloseHandle(process)
        return len(windows) < MAX_WINDOWS

    callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)(visit)
    user32.EnumWindows(callback, 0)
    return windows


def new_windows(before: list[dict], seconds: float = 6.0, settle: float = 1.0) -> list[str]:
    """Titles that appeared since ``before``. Waits for the first one and until the titles stop changing."""
    known = {(item["pid"], item["title"]) for item in before}
    deadline, found, changed_at = time.monotonic() + seconds, [], 0.0
    while time.monotonic() < deadline:
        titles = [item["title"] for item in open_windows() if (item["pid"], item["title"]) not in known]
        if titles != found:
            found, changed_at = titles, time.monotonic()
        elif found and time.monotonic() - changed_at >= settle:
            break
        time.sleep(0.2)
    return found


def describe(system_tool=None) -> dict:
    """A snapshot for the planner. A part that cannot be read is left out."""
    home = Path.home()
    # What rarely changes comes first, so the LLM server can reuse it for the next request.
    parts = {
        "installed_apps": lambda: "; ".join(sorted(
            {item["name"] for item in system_tool._get_app_candidates()})[:MAX_APPS]) if system_tool is not None else "",
        "steam_games": lambda: "; ".join(item["name"] for item in system_tool._get_installed_steam_games())
        if system_tool is not None else "",
        "home_folder": lambda: {"path": str(home), "folders": sorted(
            name for name in _entries(home) if name.endswith("\\"))},
        "user_folders": lambda: {
            name: {"path": str(path), "newest_first": _entries(path, MAX_ENTRIES if name == "desktop" else 15)}
            for name, path in user_folders().items()},
        "open_windows_front_first": open_windows,
        "now": lambda: datetime.now().astimezone().strftime("%A %Y-%m-%d %H:%M %z"),
    }
    snapshot = {}
    for name, read in parts.items():
        try:
            snapshot[name] = read()
        except Exception as exc:
            print(f"[ACTIONS] Could not read {name}: {exc}")
    return snapshot
