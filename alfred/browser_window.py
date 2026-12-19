"""Tabs of the user's own browser: show a page in the current one, list them and close some.

Browsers offer no command for this, so Alfred does what the user would do: bring the window to
the front, put the address into the address bar and press Enter. Every step is checked first,
so nothing is typed into a page or another program.

Tabs are read and closed through Windows accessibility, as a screen reader would do it. That needs
no key presses and does not bring the window to the front.
"""

from __future__ import annotations

import ctypes
import os
import re
import time
import webbrowser
import winreg
from ctypes import wintypes
from pathlib import Path
from urllib.parse import urlparse

_KEY_UP, _UNICODE = 0x0002, 0x0004
_CTRL, _ENTER, _ESCAPE, _DELETE, _L = 0x11, 0x0D, 0x1B, 0x2E, 0x4C
_MODIFIERS = (0x10, 0x11, 0x12, 0x5B, 0x5C)  # Shift, Ctrl, Alt and both Windows keys
_EDIT, _DOCUMENT, _VALUE_PATTERN = 50004, 50030, 10002
_TAB, _BUTTON, _INVOKE_PATTERN, _SELECTION_PATTERN = 50019, 50000, 10000, 10010
_MAX_DEPTH = 14


class _Keyboard(ctypes.Structure):
    _fields_ = [("key", wintypes.WORD), ("scan", wintypes.WORD), ("flags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("extra", ctypes.c_size_t)]


class _Mouse(ctypes.Structure):  # only here because it sets the size of the union
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("data", wintypes.DWORD),
                ("flags", wintypes.DWORD), ("time", wintypes.DWORD), ("extra", ctypes.c_size_t)]


class _Event(ctypes.Union):
    _fields_ = [("keyboard", _Keyboard), ("mouse", _Mouse)]


class _Input(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("event", _Event)]


def browser_programs() -> set[str]:
    """Programs that are registered in Windows as browsers."""
    found = set()
    for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        try:
            with winreg.OpenKey(root, r"SOFTWARE\Clients\StartMenuInternet") as clients:
                names = [winreg.EnumKey(clients, index) for index in range(winreg.QueryInfoKey(clients)[0])]
                for name in names:
                    try:
                        command = winreg.QueryValue(clients, rf"{name}\shell\open\command")
                    except OSError:
                        continue
                    match = re.match(r'\s*"([^"]+)"|\s*(.+?\.exe)\b', os.path.expandvars(command), re.IGNORECASE)
                    if match:
                        found.add(os.path.normcase(match.group(1) or match.group(2)))
        except OSError:
            continue
    return found


def _user32():
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.GetForegroundWindow.restype = wintypes.HWND
    for name in ("SetForegroundWindow", "IsWindow", "IsIconic", "GetWindowTextLengthW"):
        getattr(user32, name).argtypes = [wintypes.HWND]
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetAsyncKeyState.restype = ctypes.c_short
    user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_Input), ctypes.c_int]
    return user32


def _until(check, seconds: float):
    deadline = time.monotonic() + seconds
    while True:
        result = check()
        if result or time.monotonic() >= deadline:
            return result
        time.sleep(0.04)


class BrowserWindow:
    def __init__(self, handle: int):
        self.handle = handle
        self.user32 = _user32()

    def title(self) -> str:
        length = self.user32.GetWindowTextLengthW(self.handle)
        text = ctypes.create_unicode_buffer(length + 1)
        self.user32.GetWindowTextW(self.handle, text, length + 1)
        return text.value

    def in_front(self) -> bool:
        return self.user32.GetForegroundWindow() == self.handle

    def _send(self, *events: tuple[int, int, int]) -> None:
        inputs = (_Input * len(events))()
        for item, (key, scan, flags) in zip(inputs, events):
            item.type = 1
            item.event.keyboard = _Keyboard(key, scan, flags, 0, 0)
        if self.user32.SendInput(len(events), inputs, ctypes.sizeof(_Input)) != len(events):
            raise RuntimeError("Windows did not accept the key presses")

    def press(self, *keys: int) -> None:
        """Press keys together, but only while this window is in front."""
        if not self.in_front():
            raise RuntimeError("Another window came to the front")
        self._send(*[(key, 0, 0) for key in keys], *[(key, 0, _KEY_UP) for key in reversed(keys)])

    def type(self, text: str) -> None:
        if not self.in_front():
            raise RuntimeError("Another window came to the front")
        self._send(*[event for letter in text for event in ((0, ord(letter), _UNICODE), (0, ord(letter), _UNICODE | _KEY_UP))])

    def bring_to_front(self) -> None:
        if not self.user32.IsWindow(self.handle):
            raise RuntimeError("The browser window is closed")
        if self.user32.IsIconic(self.handle):
            self.user32.ShowWindow(self.handle, 9)
        if not self.in_front():
            # Windows lets only the program with the latest input change the front window. This key has no function.
            self._send((0xFC, 0, 0), (0xFC, 0, _KEY_UP))
            self.user32.SetForegroundWindow(self.handle)
        if not _until(self.in_front, 1.5):
            raise RuntimeError("Windows did not bring the browser to the front")
        if not _until(lambda: not any(self.user32.GetAsyncKeyState(key) < 0 for key in _MODIFIERS), 2):
            raise RuntimeError("The user is holding a key")


class _Accessibility:
    """Reads which control has the keyboard focus."""

    def __init__(self):
        import comtypes
        import comtypes.client

        comtypes.CoInitialize()
        module = comtypes.client.GetModule("UIAutomationCore.dll")
        self.module = module
        self.root = comtypes.client.CreateObject(module.CUIAutomation, interface=module.IUIAutomation)

    def address_text(self) -> str | None:
        """The text of the focused address bar, or None if something else has the focus."""
        try:
            focused = self.root.GetFocusedElement()
            if focused.CurrentControlType != _EDIT:
                return None
            # A text field that belongs to a page lies inside its document.
            walker, parent = self.root.ControlViewWalker, focused
            for _ in range(60):
                parent = walker.GetParentElement(parent)
                if not parent:
                    break
                if parent.CurrentControlType == _DOCUMENT:
                    return None
            pattern = focused.GetCurrentPattern(_VALUE_PATTERN)
            return pattern.QueryInterface(self.module.IUIAutomationValuePattern).CurrentValue or ""
        except Exception:
            return None


    def _children(self, element):
        walker = self.root.ControlViewWalker
        child = walker.GetFirstChildElement(element)
        while child:
            yield child
            child = walker.GetNextSiblingElement(child)

    def _tabs(self, handle: int) -> list:
        found = []

        def visit(element, depth: int) -> None:
            for child in self._children(element):
                kind = child.CurrentControlType
                if kind == _TAB:
                    found.append(child)
                elif kind != _DOCUMENT and depth < _MAX_DEPTH:  # a page may contain tabs of its own
                    visit(child, depth + 1)

        visit(self.root.ElementFromHandle(handle), 0)
        # Side panels may have tabs as well. Those of the window itself come first.
        return [tab for tab in found if tab.CurrentClassName == found[0].CurrentClassName]

    def _is_current(self, tab) -> bool:
        pattern = tab.GetCurrentPattern(_SELECTION_PATTERN)
        return bool(pattern and pattern.QueryInterface(self.module.IUIAutomationSelectionItemPattern).CurrentIsSelected)

    def tabs(self, handle: int) -> list[dict]:
        """The tabs of a browser window from left to right. An ID stays the same as long as its tab exists."""
        return [{"id": tuple(tab.GetRuntimeId()), "title": tab.CurrentName or "", "current": self._is_current(tab)}
                for tab in self._tabs(handle)]

    def select(self, handle: int, tab_id: tuple) -> None:
        """Make this tab the current one of its window."""
        tab = next((tab for tab in self._tabs(handle) if tuple(tab.GetRuntimeId()) == tab_id), None)
        pattern = tab.GetCurrentPattern(_SELECTION_PATTERN) if tab is not None else None
        if not pattern:
            raise RuntimeError("The tab cannot be selected")
        pattern.QueryInterface(self.module.IUIAutomationSelectionItemPattern).Select()
        if not _until(lambda: self._is_current(tab), 2):
            raise RuntimeError("The browser did not switch to the tab")

    def press_close(self, handle: int, tab_id: tuple) -> None:
        """Press the close button of exactly this tab."""
        for attempt in range(2):
            tab = next((tab for tab in self._tabs(handle) if tuple(tab.GetRuntimeId()) == tab_id), None)
            if tab is None:
                raise RuntimeError("The tab is already closed")
            buttons = [child for child in self._children(tab) if child.CurrentControlType == _BUTTON]
            button = next((item for item in buttons if "close" in (item.CurrentClassName or "").lower()),
                          buttons[-1] if buttons else None)
            pattern = button.GetCurrentPattern(_INVOKE_PATTERN) if button is not None else None
            if pattern:
                pattern.QueryInterface(self.module.IUIAutomationInvokePattern).Invoke()
                return
            selection = tab.GetCurrentPattern(_SELECTION_PATTERN)
            if attempt or not selection:
                break
            # A narrow tab shows its button only while it is the current one.
            selection.QueryInterface(self.module.IUIAutomationSelectionItemPattern).Select()
            time.sleep(0.3)
        raise RuntimeError("The tab has no close button, so it is probably pinned")


class BrowserTabs:
    """Gives the tabs of all browser windows short numbers, which stay valid until the next list."""

    def __init__(self, accessibility=None):
        self._accessibility = accessibility or _Accessibility
        self._known: dict[int, tuple[int, tuple]] = {}

    def list(self, handles: list[int]) -> list[dict]:
        reader, windows, known = self._accessibility(), [], {}
        for handle in handles:
            shown = []
            for tab in reader.tabs(handle):
                number = len(known) + 1
                known[number] = (handle, tab["id"])
                shown.append({"tab": number, "title": tab["title"][:120], **({"current": True} if tab["current"] else {})})
            windows.append({"browser_window": handle, "tabs_left_to_right": shown})
        self._known = known
        return windows

    @staticmethod
    def _open_tabs(reader, handle: int) -> dict[tuple, str]:
        try:
            return {tab["id"]: tab["title"] for tab in reader.tabs(handle)}
        except Exception:
            return {}  # the window closes together with its last tab

    def titles(self, numbers: list[int]) -> list[str]:
        """The titles of these tabs now. Raises if one of them is unknown or closed."""
        reader, titles = self._accessibility(), []
        for number in numbers:
            handle, tab_id = self._known.get(number, (0, ()))
            title = self._open_tabs(reader, handle).get(tab_id) if handle else None
            if title is None:
                raise ValueError(f"There is no open tab number {number}. Use list_browser_tabs again")
            titles.append(title)
        return titles

    def close(self, numbers: list[int]) -> None:
        self.titles(numbers)
        reader = self._accessibility()
        for number in numbers:
            handle, tab_id = self._known[number]
            title = self._open_tabs(reader, handle).get(tab_id, "")
            reader.press_close(handle, tab_id)
            if not _until(lambda: tab_id not in self._open_tabs(reader, handle), 3):
                raise RuntimeError(f"The tab {title[:80]!r} is still open. The page may be asking whether to leave it")


def show_in_current_tab(handle: int, url: str, window=None, accessibility=None) -> str:
    """Replace the page in the current tab of a browser window. Returns the new title."""
    if urlparse(url).scheme not in {"http", "https"} or re.search(r"[\s\x00-\x1f]", url):
        raise ValueError("Only an http or https address can be shown in a tab")
    window = window or BrowserWindow(handle)
    accessibility = accessibility or _Accessibility()
    window.bring_to_front()
    before = window.title()
    for _ in range(2):
        window.press(_CTRL, _L)
        if _until(lambda: accessibility.address_text() is not None, 1):
            break
        window.press(_ESCAPE)  # a video in full screen hides the address bar
        time.sleep(0.4)
    else:
        raise RuntimeError("The address bar of the browser did not react")
    window.type(url)
    window.press(_DELETE)  # removes what the browser adds as a suggestion
    if not _until(lambda: accessibility.address_text() == url, 1.5):
        window.press(_ESCAPE)
        raise RuntimeError("The address did not arrive in the address bar")
    window.press(_ENTER)
    _until(lambda: window.title() != before, 4)
    return window.title()


def _site(url: str) -> str:
    return (urlparse(url).hostname or "").removeprefix("www.").removeprefix("m.")


class OwnPages:
    """The tabs in which Alfred opened something, one for each site.

    The next page of a site takes the place of the previous one, so a new song does not play together
    with the old one.
    """

    def __init__(self, windows, accessibility=None, show=None, open_page=None):
        self._windows = windows
        self._accessibility = accessibility
        self._show, self._open_page = show, open_page
        self._tabs: dict[str, tuple[int, tuple]] = {}

    def _reader(self):
        return (self._accessibility or _Accessibility)()

    def _display(self, window: int, url: str) -> str:
        return (self._show or show_in_current_tab)(window, url)

    def _all(self, reader) -> dict[tuple[int, tuple], bool]:
        found = {}
        for handle in self._windows():
            try:
                found.update({(handle, tab["id"]): tab["current"] for tab in reader.tabs(handle)})
            except Exception:
                continue  # this window is just closing
        return found

    def replace(self, url: str, window: int | None = None) -> str | None:
        """Show a page where Alfred opened the last one of this site. Returns the new title, or None without such a tab."""
        tab = self._tabs.get(_site(url))
        if tab is None or window not in (None, tab[0]):
            return None
        reader = self._reader()
        if tab not in self._all(reader):
            del self._tabs[_site(url)]
            return None
        try:
            reader.select(*tab)
            return self._display(tab[0], url)
        except Exception as exc:
            print(f"[ACTIONS] The tab could not show the new page, so a new tab takes its place: {exc}")
            reader.press_close(*tab)
            del self._tabs[_site(url)]
            return None

    def show_in(self, window: int, url: str) -> str:
        """Show a page in the current tab of a window."""
        title = self._display(window, url)
        self._remember(url, lambda tabs: [tab for tab, current in tabs.items() if current and tab[0] == window])
        return title

    def open_new(self, url: str) -> None:
        try:
            before = self._all(self._reader())
        except Exception as exc:
            print(f"[ACTIONS] The browser tabs cannot be read: {exc}")
            before = None
        (self._open_page or webbrowser.open)(url)
        if before is not None:
            # A browser that has just started may bring back older tabs, so the current one counts.
            self._remember(url, lambda tabs: [tab for tab, current in tabs.items() if current and tab not in before])

    def _remember(self, url: str, choose) -> None:
        self._tabs.pop(_site(url), None)
        try:
            reader = self._reader()
            found = _until(lambda: choose(self._all(reader)), 4)
        except Exception as exc:
            print(f"[ACTIONS] The browser tabs cannot be read: {exc}")
            return
        if found:
            self._tabs[_site(url)] = found[0]


def is_browser(program: str, browsers: set[str] | None = None) -> bool:
    return os.path.normcase(str(Path(program))) in (browser_programs() if browsers is None else browsers)
