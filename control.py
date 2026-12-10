"""
Controlling the real mouse pointer, safely.

Two safety nets:
1. The hotkey Ctrl+Option+G switches gaze control on/off from ANY app,
   because it listens to the whole keyboard, not just Glance's window.
2. PyAutoGUI's corner failsafe stays on: shove the pointer (with your
   trackpad or mouse) into any corner of the screen and Glance stops.

Both need macOS permission: System Settings > Privacy & Security >
Accessibility, with your Terminal app switched on.
"""

import time

import pyautogui
from pynput import keyboard

pyautogui.FAILSAFE = True   # corner failsafe ON (this is also the default)
pyautogui.PAUSE = 0         # PyAutoGUI normally waits 0.1 s after every
                            # action; we move the pointer ~30 times a second

G_KEY_CODE = 5              # the Mac's internal number for the G key
CTRL_KEYS = {keyboard.Key.ctrl, keyboard.Key.ctrl_l, keyboard.Key.ctrl_r}
OPTION_KEYS = {keyboard.Key.alt, keyboard.Key.alt_l, keyboard.Key.alt_r,
               keyboard.Key.alt_gr}

HOTKEY_NAME = "Ctrl+Option+G"
STILL_POINTS = 6            # ignore pointer moves smaller than this


class OnOffSwitch:
    """Listens for Ctrl+Option+G anywhere and flips `enabled`."""

    def __init__(self):
        self.enabled = False
        self.last_key_time = 0.0      # when you last pressed any key
        self.ctrl_down = False
        self.option_down = False
        # The listener runs in the background, alongside the main program.
        self.listener = keyboard.Listener(on_press=self._pressed,
                                          on_release=self._released)
        self.listener.start()
        self.listener.wait()
        # On a Mac, pynput reports whether it's allowed to see keypresses.
        self.works = getattr(self.listener, "IS_TRUSTED", True)

    def _pressed(self, key):
        self.last_key_time = time.monotonic()
        if key in CTRL_KEYS:
            self.ctrl_down = True
        elif key in OPTION_KEYS:
            self.option_down = True
        elif self.ctrl_down and self.option_down and _is_g(key):
            self.enabled = not self.enabled
            print(f"Gaze control {'ON' if self.enabled else 'OFF'} ({HOTKEY_NAME})")

    def _released(self, key):
        if key in CTRL_KEYS:
            self.ctrl_down = False
        elif key in OPTION_KEYS:
            self.option_down = False

    def typed_recently(self, seconds):
        """True if any key was pressed in the last `seconds`. Hands on a
        keyboard can look like a pinch, so we don't click while you type."""
        return time.monotonic() - self.last_key_time < seconds

    def stop(self):
        self.listener.stop()


def _is_g(key):
    # Holding Option changes the letter G types (to ©), so check the
    # physical key number as well as the letter.
    char = getattr(key, "char", None) or ""
    return getattr(key, "vk", None) == G_KEY_CODE or char.lower() in ("g", "©")


class Pointer:
    """Moves the real mouse pointer."""

    def __init__(self):
        self.width, self.height = pyautogui.size()
        self.last = None

    def move_to(self, x, y):
        # Stay 1 point away from the edges, so your *gaze* can never trip the
        # corner failsafe by itself - only you pushing the pointer there can.
        x = min(max(round(x), 1), self.width - 2)
        y = min(max(round(y), 1), self.height - 2)
        if self.last and abs(x - self.last[0]) + abs(y - self.last[1]) < STILL_POINTS:
            return
        # Before moving, PyAutoGUI checks whether the pointer is sitting in a
        # corner; if so it raises FailSafeException, which stops Glance.
        pyautogui.moveTo(x, y)
        self.last = (x, y)

    def click(self):
        """Left-click wherever the pointer is right now. (Like moveTo, this
        checks the corner failsafe first.)"""
        pyautogui.click()
