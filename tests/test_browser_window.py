"""The steps of changing a tab, with a stand-in for the window. No key is pressed."""

import unittest

from alfred.browser_window import BrowserTabs, OwnPages, show_in_current_tab


class Window:
    def __init__(self, bar_after=1, shown=None):
        self.bar_after, self.shown, self.keys, self.text = bar_after, shown, [], None

    def bring_to_front(self):
        self.keys.append("front")

    def title(self):
        return "new" if self.keys[-1:] == [(0x0D,)] else "old"

    def press(self, *keys):
        self.keys.append(keys)

    def type(self, text):
        self.text = text

    def address_text(self):
        if self.keys.count((0x11, 0x4C)) < self.bar_after:
            return None
        return (self.shown or self.text) if self.text else ""


class TabTests(unittest.TestCase):
    url = "https://www.youtube.com/watch?v=abcdefghijk"

    def test_address_is_entered_after_the_address_bar_has_the_focus(self):
        for attempts in (1, 2):
            window = Window(bar_after=attempts)
            self.assertEqual(show_in_current_tab(1, self.url, window, window), "new")
            self.assertEqual((window.text, window.keys[-1]), (self.url, (0x0D,)))

    def test_nothing_is_typed_without_an_address_bar(self):
        window = Window(bar_after=99)
        with self.assertRaisesRegex(RuntimeError, "address bar"):
            show_in_current_tab(1, self.url, window, window)
        self.assertIsNone(window.text)

    def test_enter_is_not_pressed_if_the_address_is_wrong(self):
        window = Window(shown="https://example.com/other")
        with self.assertRaises(RuntimeError):
            show_in_current_tab(1, self.url, window, window)
        self.assertNotIn((0x0D,), window.keys)

    def test_only_web_addresses_are_accepted(self):
        for url in ("javascript:alert(1)", "file:///C:/x", "https://a.b/ c", "https://a.b/\n"):
            with self.assertRaises(ValueError):
                show_in_current_tab(1, url, Window(), Window())


class OpenTabs:
    """Two windows whose tabs can be closed. A window without tabs is gone."""

    def __init__(self, asks=()):
        self.windows = {10: ["song", "other song"], 20: ["mail"]}
        self.asks = asks

    def tabs(self, handle):
        if not self.windows[handle]:
            raise OSError("no such window")
        return [{"id": (title,), "title": title.title(), "current": index == 0} for index, title in enumerate(self.windows[handle])]

    def press_close(self, handle, tab_id):
        if tab_id[0] not in self.asks:
            self.windows[handle].remove(tab_id[0])


class OwnPageTests(unittest.TestCase):
    old, new = "https://www.youtube.com/watch?v=old", "https://www.youtube.com/watch?v=new"

    def setUp(self):
        self.browser, self.shown = OpenTabs(), []
        self.browser.select = lambda handle, tab_id: self.shown.append(tab_id[0])
        self.pages = OwnPages(lambda: [handle for handle, tabs in self.browser.windows.items() if tabs],
                              lambda: self.browser, self.show, lambda url: self.browser.windows[10].insert(0, url))

    def show(self, handle, url):
        self.shown.append(url)
        return "new title"

    def test_next_song_takes_the_place_of_the_last_one(self):
        self.assertIsNone(self.pages.replace(self.new))
        self.pages.open_new(self.old)
        self.browser.windows[10].insert(0, "something else in front")
        self.assertEqual(self.pages.replace(self.new), "new title")
        self.assertEqual(self.shown, [self.old, self.new])
        # Other sites and other windows are left alone, and a closed tab is forgotten.
        self.assertIsNone(self.pages.replace("https://chess.com"))
        self.assertIsNone(self.pages.replace(self.new, window=20))
        self.browser.windows[10].remove(self.old)
        self.assertIsNone(self.pages.replace(self.new))

    def test_old_song_never_goes_on_if_its_tab_cannot_be_used(self):
        def broken(handle, url):
            raise RuntimeError("The address bar of the browser did not react")

        self.pages.open_new(self.old)
        self.pages._show = broken
        self.assertIsNone(self.pages.replace(self.new))
        self.assertNotIn(self.old, self.browser.windows[10])


class ClosingTests(unittest.TestCase):
    def test_exactly_the_chosen_tabs_are_closed(self):
        browser = OpenTabs()
        tabs = BrowserTabs(lambda: browser)
        shown = tabs.list([10, 20])
        self.assertEqual([tab["tab"] for window in shown for tab in window["tabs_left_to_right"]], [1, 2, 3])
        self.assertEqual(tabs.titles([1]), ["Song"])
        tabs.close([1])
        self.assertEqual(browser.windows, {10: ["other song"], 20: ["mail"]})
        # The numbers still belong to the same tabs, although their places changed.
        with self.assertRaisesRegex(ValueError, "number 1"):
            tabs.close([2, 1])
        tabs.close([2, 3])
        self.assertEqual(browser.windows, {10: [], 20: []})

    def test_page_that_asks_before_it_closes_is_reported(self):
        tabs = BrowserTabs(lambda: OpenTabs(asks=("mail",)))
        tabs.list([20])
        with self.assertRaisesRegex(RuntimeError, "still open"):
            tabs.close([1])


if __name__ == "__main__":
    unittest.main()
