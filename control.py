"""
Controlling the real mouse pointer, safely.

Two safety nets:
1. The hotkey Ctrl+Option+G switches gaze control on/off from ANY app,
   because it listens to the whole keyboard, not just Glance's window.
   (Ctrl+Option+H likewise switches head fine-tuning on/off.)
2. PyAutoGUI's corner failsafe stays on: shove the pointer (with your
   trackpad or mouse) into any corner of the screen and Glance stops.

Both need macOS permission: System Settings > Privacy & Security, with
your Terminal app switched on under Accessibility AND Input Monitoring.
"""

import time

import pyautogui
import Quartz                # macOS's own event system (PyAutoGUI uses it too)
from pynput import keyboard

pyautogui.FAILSAFE = True   # corner failsafe ON (this is also the default)
pyautogui.PAUSE = 0         # PyAutoGUI normally waits 0.1 s after every
                            # action; we move the pointer ~30 times a second

G_KEY_CODE = 5              # the Mac's internal numbers for the G and H keys
H_KEY_CODE = 4
CTRL_KEYS = {keyboard.Key.ctrl, keyboard.Key.ctrl_l, keyboard.Key.ctrl_r}
OPTION_KEYS = {keyboard.Key.alt, keyboard.Key.alt_l, keyboard.Key.alt_r,
               keyboard.Key.alt_gr}

HOTKEY_NAME = "Ctrl+Option+G"
HEAD_HOTKEY_NAME = "Ctrl+Option+H"
STILL_POINTS = 6            # ignore pointer moves smaller than this


class OnOffSwitch:
    """Listens anywhere for Ctrl+Option+G (flips `enabled`) and
    Ctrl+Option+H (flips `head_fine_tune`)."""

    def __init__(self):
        self.enabled = False
        self.head_fine_tune = False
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
        elif self.ctrl_down and self.option_down and _is_key(key, G_KEY_CODE, "g©"):
            self.enabled = not self.enabled
            print(f"Gaze control {'ON' if self.enabled else 'OFF'} ({HOTKEY_NAME})")
        elif self.ctrl_down and self.option_down and _is_key(key, H_KEY_CODE, "h˙"):
            self.head_fine_tune = not self.head_fine_tune
            print(f"Head fine-tuning {'ON' if self.head_fine_tune else 'OFF'} ({HEAD_HOTKEY_NAME})")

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


def _is_key(key, code, letters):
    # Holding Option changes the letter a key types (G becomes ©), so check
    # the physical key number as well as the letters.
    char = (getattr(key, "char", None) or "").lower()
    return getattr(key, "vk", None) == code or (char != "" and char in letters)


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

    def click(self, count=1):
        """Left-click wherever the pointer is right now. count=2 makes it the
        second half of a double-click, 3 a triple-click.

        On a Mac, a double-click isn't just two clicks: each click carries a
        "click number" that apps read. PyAutoGUI doesn't set it, so we send
        the click ourselves through macOS's event system."""
        pyautogui.failSafeCheck()          # corner failsafe, as PyAutoGUI does
        x, y = pyautogui.position()
        for kind in (Quartz.kCGEventLeftMouseDown, Quartz.kCGEventLeftMouseUp):
            event = Quartz.CGEventCreateMouseEvent(None, kind, (x, y), Quartz.kCGMouseButtonLeft)
            Quartz.CGEventSetIntegerValueField(event, Quartz.kCGMouseEventClickState, count)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)

    def scroll(self, lines):
        """Scroll whatever is under the pointer. Positive = up."""
        pyautogui.scroll(lines)            # also checks the corner failsafe
