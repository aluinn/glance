"""
Glance — control your Mac with your eyes and a pinch.

STAGE 1: Show the webcam with irises and hand landmarks drawn on it.
STAGE 2: Detect a thumb-to-index pinch and print "click" once per pinch.
STAGE 3: 9-dot calibration, an accuracy check, and an on-screen gaze dot.
STAGE 4: Smooth the jitter, then let your gaze move the real pointer.
STAGE 5: Pinch to click. The pointer freezes as your fingers close, so the
         click lands where you were aiming.
EXTRA:   Gestures like Vision Pro: tap = click (on release), two quick taps =
         double-click, pinch and move your hand up/down = scroll.
EXTRA:   Head fine-tuning. Once your eyes rest, the pointer locks; small
         head turns then nudge it precisely. Switched on automatically if
         the accuracy check says gaze alone is rough.

How to run (from the glance folder, in Terminal):
    .venv/bin/python glance.py

Safety:
  - Ctrl+Option+G turns gaze control on/off from any app.
  - Ctrl+Option+H turns head fine-tuning on/off from any app.
  - Push the pointer into any screen corner (with your trackpad) to stop Glance.
  - Q or Esc in a Glance window quits.

Privacy: video frames live only in memory, one at a time. Nothing is saved.
"""

import time
from collections import deque

import cv2
import numpy as np
import pyautogui

from calibration import (Quit, Screen, calibrate, check_keys, measure_accuracy,
                         paste, show_results, summarise, write)
from aim import Aim
from control import HEAD_HOTKEY_NAME, HOTKEY_NAME, OnOffSwitch, Pointer
from gaze import eye_features, head_position
from gestures import Gestures
from pinch import PINCH_END
from tracking import CYAN, GREEN, GREY, RED, WHITE, Tracker, annotated

STATUS_WINDOW = "Glance status"
STATUS_WIDTH = 360
FREEZE_LIMIT = 0.6     # seconds fingers may hover half-closed before unfreezing
TYPING_PAUSE = 1.0     # ignore gestures this many seconds after any keypress
ROUGH_ERROR = 60       # accuracy-check error (points) above which head
                       # fine-tuning switches on automatically


def read_face(snap, model):
    """Returns (gaze, head): where you're looking as screen fractions (0-1),
    and your head position. Both are None if your face isn't visible or
    you're blinking."""
    if snap.face is None:
        return None, None
    height, width = snap.frame.shape[:2]
    features = eye_features(snap.face, width, height)
    if features is None:
        return None, None
    return model.predict(features), head_position(snap.face, width, height)


def head_status(aim, switch):
    if not switch.head_fine_tune:
        return "head: off"
    return "head: LOCKED" if aim.locked else "head: following eyes"


def wobble(points):
    """How much a set of recent points wanders (average distance from their
    middle), in points. Used to show how well smoothing works."""
    if len(points) < 5:
        return 0.0
    data = np.array(points)
    return float(np.mean(np.linalg.norm(data - data.mean(axis=0), axis=1)))


GESTURE_NAMES = {1: "CLICK", 2: "DOUBLE-CLICK", 3: "TRIPLE-CLICK"}


def practice(screen, tracker, model, aim, switch):
    """Full-screen practice: grey dot = raw guess, cyan dot = where the
    pointer would go (a ring round it means it's locked for head
    fine-tuning). Returns "control" (Space) or "recalibrate" (C)."""
    aim.reset()
    gestures = Gestures()
    last_gesture, gesture_until = "", 0.0
    raw_recent, smooth_recent = deque(maxlen=30), deque(maxlen=30)
    while True:
        snap = tracker.read()
        if snap is None:
            continue
        now = time.monotonic()
        # Try the gestures here safely: nothing is clicked or scrolled.
        height, width = snap.frame.shape[:2]
        for kind, amount in gestures.update(snap.hand_result, now, width, height):
            last_gesture = GESTURE_NAMES[amount] if kind == "click" else f"SCROLL {amount:+d}"
            gesture_until = now + 0.8
        img = screen.blank()
        guess, head = read_face(snap, model)
        if guess is None:
            write(img, "I can't see your eyes", screen.height // 2, 1.0, RED)
        else:
            raw = screen.to_pixels(guess)
            aimed = aim.update(raw, head, now, switch.head_fine_tune)
            raw_recent.append(raw)
            smooth_recent.append(aimed)
            centre = (int(aimed[0]), int(aimed[1]))
            cv2.circle(img, raw, 6, GREY, -1)
            cv2.circle(img, centre, 18, CYAN, -1)
            if aim.locked:
                cv2.circle(img, centre, 28, WHITE, 2)

        write(img, "Practice: grey = raw guess, cyan = where the pointer would go", 50, 1.0)
        write(img, f"Rest your eyes on one spot. Wobble over the last second: "
                   f"raw {wobble(raw_recent):.0f} pt, pointer {wobble(smooth_recent):.0f} pt", 90, 0.75)
        if switch.head_fine_tune:
            write(img, "Head fine-tuning ON: rest your eyes until a white ring appears, "
                       "then turn or nod your head slightly to nudge.", 125, 0.65, CYAN)
        write(img, f"{head_status(aim, switch)}   (H or {HEAD_HOTKEY_NAME} switches head fine-tuning)",
              160, 0.65, GREY)
        write(img, "Try gestures (nothing is clicked here): tap = click, two quick taps = double-click, "
                   "pinch + move hand up/down = scroll", screen.height - 120, 0.6, GREY)
        if now < gesture_until:
            write(img, last_gesture, screen.height - 160, 1.0, CYAN)
        if switch.works:
            write(img, f"SPACE: control the real pointer   C: recalibrate   Q/Esc: quit",
                  screen.height - 40, 0.8, GREEN)
        else:
            write(img, "Pointer control is disabled: the off-switch hotkey has no permission (see Terminal).",
                  screen.height - 80, 0.75, RED)
            write(img, "C: recalibrate   Q/Esc: quit", screen.height - 40, 0.8, GREEN)

        key = screen.show(img)
        if key == ord("h"):
            switch.head_fine_tune = not switch.head_fine_tune
        if key == ord(" ") and switch.works:
            return "control"
        if key == ord("c"):
            return "recalibrate"


def control(screen, tracker, model, aim, switch):
    """Move the real pointer with your gaze. A small status window shows the
    camera. Returns "recalibrate" when you press C in that window."""
    pointer = Pointer()
    gestures = Gestures()
    pinch = gestures.pinch
    closing_since = None       # when your fingers started closing
    flash, flash_until = "", 0.0   # what to show in the status window, and until when
    aim.reset()
    switch.enabled = True
    print(f"Gaze control ON. Press {HOTKEY_NAME} in any app to turn it off/on.")

    cv2.namedWindow(STATUS_WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow(STATUS_WINDOW, screen.width - STATUS_WIDTH - 20, 40)

    try:
        while True:
            snap = tracker.read()
            if snap is None:
                continue
            now = time.monotonic()
            height, width = snap.frame.shape[:2]
            events = gestures.update(snap.hand_result, now, width, height)

            # Freeze the pointer as soon as your fingers start closing (the
            # pinch ratio drops below PINCH_END), and keep it frozen for the
            # whole pinch. If they just hover half-closed, let go after a bit.
            closing = pinch.ratio is not None and pinch.ratio < PINCH_END
            if pinch.pinching or closing:
                closing_since = closing_since or now
            else:
                closing_since = None
            # Also stay frozen just after a tap, so a second tap (double-click)
            # lands in exactly the same place.
            frozen = (pinch.pinching or gestures.tap_pending(now)
                      or (closing_since is not None and now - closing_since < FREEZE_LIMIT))

            for kind, amount in events:
                if not switch.enabled:
                    print(f"{kind} ignored: control is off")
                elif switch.typed_recently(TYPING_PAUSE):
                    print(f"{kind} ignored: you were typing")
                elif kind == "click":
                    pointer.click(amount)      # clicks where the pointer is frozen
                    flash, flash_until = GESTURE_NAMES[amount], now + 0.5
                    print(GESTURE_NAMES[amount].lower())
                else:
                    pointer.scroll(amount)
                    flash, flash_until = "SCROLL", now + 0.3

            guess, head = read_face(snap, model)
            if guess is not None:
                # Keep aiming even while frozen, so the pointer carries on
                # from where you're looking once you let go.
                x, y = aim.update(screen.to_screen(guess), head, now, switch.head_fine_tune)
                if switch.enabled and not frozen:
                    pointer.move_to(x, y)
            # If your face is lost or you blink, the pointer simply stays put.

            # Status window: camera picture plus a coloured banner.
            camera = annotated(snap, pinch.pinching)
            camera = cv2.resize(camera, (STATUS_WIDTH, int(camera.shape[0] * STATUS_WIDTH / camera.shape[1])))
            banner = np.full((95, STATUS_WIDTH, 3), 30, np.uint8)
            on = switch.enabled
            cv2.putText(banner, "CONTROL ON" if on else "CONTROL OFF", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, GREEN if on else RED, 2)
            if now < flash_until:
                cv2.putText(banner, flash, (200, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, CYAN, 2)
            elif on and frozen:
                cv2.putText(banner, "frozen", (200, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREY, 2)
            cv2.putText(banner, head_status(aim, switch), (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, CYAN if aim.locked and switch.head_fine_tune else GREY, 1)
            cv2.putText(banner, f"{HOTKEY_NAME}: on/off  ...+H: head  C: recal  Q: quit",
                        (10, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.42, WHITE, 1)
            cv2.imshow(STATUS_WINDOW, np.vstack([banner, camera]))

            key = check_keys()        # keys only reach us if this window is in front
            if key == ord(" "):
                switch.enabled = not switch.enabled
            elif key == ord("h"):
                switch.head_fine_tune = not switch.head_fine_tune
            elif key == ord("c"):
                return "recalibrate"
    finally:
        switch.enabled = False
        cv2.destroyWindow(STATUS_WINDOW)
        for _ in range(5):
            cv2.waitKey(1)


def main():
    try:
        tracker = Tracker()
    except RuntimeError as problem:
        print(problem)
        return
    switch = OnOffSwitch()
    if not switch.works:
        print(f"\nWARNING: macOS isn't letting Glance see the keyboard, so the {HOTKEY_NAME}\n"
              "off-switch can't work. For safety, Glance won't move the real pointer.\n"
              "Fix: System Settings > Privacy & Security. Switch on your Terminal app\n"
              "under BOTH 'Accessibility' and 'Input Monitoring'. Then quit Terminal\n"
              "completely (Cmd+Q), reopen it, and run Glance again.\n")
    screen = Screen()
    print(f"Glance stage 5 running. Screen is {screen.width} x {screen.height} points.")
    try:
        while True:
            model = calibrate(screen, tracker)
            if model is None:
                continue
            results = measure_accuracy(screen, tracker, model)
            lines = summarise(results, screen)
            print("\n".join(["", "Accuracy check:"] + ["  " + line for line in lines]))
            for r in results:
                print(f"    dot at {r['target'].astype(int)}: off by {r['error']:.0f} pt, jitter {r['spread']:.0f} pt")
            if show_results(screen, results, lines) == "recalibrate":
                continue

            jitter = np.mean([r["spread"] for r in results]) if results else 60
            error = np.mean([r["error"] for r in results]) if results else 999
            aim = Aim(jitter)
            print(f"Smoothing: a gaze jump counts as real beyond {aim.smoother.jump_distance:.0f} pt.")

            # Honest call: if gaze alone is too rough for buttons, turn on
            # head fine-tuning. You can still switch it with H / Ctrl+Option+H.
            switch.head_fine_tune = error > ROUGH_ERROR
            print(f"Head fine-tuning {'ON' if switch.head_fine_tune else 'OFF'}: average error was "
                  f"{error:.0f} pt ({'over' if switch.head_fine_tune else 'within'} {ROUGH_ERROR} pt).")

            if practice(screen, tracker, model, aim, switch) == "recalibrate":
                continue
            screen.close()                     # get out of the way of your apps
            control(screen, tracker, model, aim, switch)
            screen.open()                      # back to full screen to recalibrate
    except Quit:
        pass
    except pyautogui.FailSafeException:
        print("\nFailsafe: the pointer was pushed into a screen corner. Glance stopped.")
    finally:
        switch.enabled = False
        switch.stop()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
