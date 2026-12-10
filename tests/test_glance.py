"""
Automatic checks for Glance. They use a fake camera, fake windows and a
fake mouse, so they never need the webcam and never move your real pointer.

Run them from the glance folder:
    .venv/bin/python -m unittest discover -s tests -t .
"""

import random
import unittest
from types import SimpleNamespace as P
from unittest import mock

import cv2
import numpy as np
import pyautogui

import aim
import calibration
import control
import glance
import tracking
from gaze import GazeModel, eye_features, head_position
from pinch import PinchDetector
from smoothing import GazeSmoother

SCREEN_W, SCREEN_H = 1512, 982


# --- Fakes ----------------------------------------------------------------

def fake_hand(ratio):
    """A hand whose thumb-index gap is `ratio` times its palm size."""
    points = [P(x=0, y=0, z=0) for _ in range(21)]
    points[9] = P(x=0, y=0.1, z=0)
    points[8] = P(x=ratio * 0.1, y=0, z=0)
    return P(hand_landmarks=[], hand_world_landmarks=[points])


NO_HAND = P(hand_landmarks=[], hand_world_landmarks=[])


def fake_face(target, rng, noise=0.6):
    """478 face points whose irises look at `target` (screen fractions)."""
    tx, ty = target
    points = [P(x=0.5, y=0.5) for _ in range(478)]

    def put(i, px, py):
        points[i] = P(x=px / 1280, y=py / 720)

    for outer, inner, top, bottom, iris, cx in [(33, 133, 159, 145, 468, 560),
                                                (263, 362, 386, 374, 473, 720)]:
        put(outer, cx - 30 if cx < 640 else cx + 30, 360)
        put(inner, cx + 30 if cx < 640 else cx - 30, 360)
        h = 0.18 * (tx - 0.5) + 0.03 * (tx - 0.5) ** 2
        v = 0.07 * (ty - 0.5)
        o = 0.30 - 0.06 * (ty - 0.5)
        put(iris, cx + 60 * h + rng.normal(0, noise), 360 + 60 * v + rng.normal(0, noise))
        put(top, cx, 360 - 30 * o)
        put(bottom, cx, 360 + 30 * o)
    return points


class FakeMouse:
    """Replaces PyAutoGUI's Mac functions so nothing real moves or clicks."""

    def __init__(self):
        self.position = [700, 500]
        self.moves, self.clicks = [], []
        self.patches = [
            mock.patch.object(pyautogui.platformModule, "_moveTo", self._move),
            mock.patch.object(pyautogui.platformModule, "_click", lambda x, y, b: self.clicks.append((x, y))),
            mock.patch.object(pyautogui.platformModule, "_multiClick",
                              lambda x, y, b, n, i=0.0: self.clicks.append((x, y))),
            mock.patch.object(pyautogui, "position", lambda *a: pyautogui.Point(*self.position)),
            mock.patch.object(pyautogui, "size", lambda: pyautogui.Size(SCREEN_W, SCREEN_H)),
        ]

    def _move(self, x, y):
        self.position = [x, y]
        self.moves.append((x, y))

    def __enter__(self):
        for p in self.patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in self.patches:
            p.stop()


def fake_windows(keys):
    """Replace OpenCV's window functions; waitKey returns scripted keys."""
    def wait_key(ms=0):
        return keys.pop(0) if keys else 255
    names = dict(namedWindow=None, setWindowProperty=None, imshow=None, destroyWindow=None,
                 destroyAllWindows=None, moveWindow=None)
    patches = [mock.patch.object(cv2, n, lambda *a: None) for n in names]
    patches.append(mock.patch.object(cv2, "waitKey", wait_key))
    patches.append(mock.patch.object(cv2, "getWindowImageRect", lambda *a: (0, 0, SCREEN_W, SCREEN_H)))
    return patches


class FakeClock:
    """Each call moves time on by one frame (1/30 s)."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        self.now += 1 / 30
        return self.now


# --- Pinch ------------------------------------------------------------------

class PinchTests(unittest.TestCase):
    def count(self, ratios):
        detector = PinchDetector()
        return sum(detector.update(NO_HAND if r is None else fake_hand(r)) for r in ratios)

    def test_one_click_per_pinch(self):
        self.assertEqual(self.count([0.8] * 3 + [0.1] * 5 + [0.8] * 3 + [0.1] * 5), 2)

    def test_hovering_near_threshold_does_not_repeat(self):
        self.assertEqual(self.count([0.8] * 3 + [0.1] * 4 + [0.3, 0.35] * 10), 1)

    def test_single_frame_glitches_ignored(self):
        self.assertEqual(self.count([0.8] * 3 + [0.1, 0.8] * 5), 0)

    def test_brief_hand_dropout_mid_pinch(self):
        self.assertEqual(self.count([0.8] * 3 + [0.1] * 4 + [None] * 3 + [0.1] * 4), 1)


# --- Gaze -------------------------------------------------------------------

class GazeTests(unittest.TestCase):
    def test_model_learns_mapping(self):
        rng = np.random.default_rng(0)
        cal = [(x, y) for y in (0.1, 0.5, 0.9) for x in (0.1, 0.5, 0.9)]
        feats, targets = [], []
        for t in cal:
            for _ in range(30):
                feats.append(eye_features(fake_face(t, rng), 1280, 720))
                targets.append(t)
        model = GazeModel()
        model.fit(feats, targets)
        errors = []
        for t in [(0.3, 0.3), (0.7, 0.7), (0.5, 0.5)]:
            guesses = [model.predict(eye_features(fake_face(t, rng), 1280, 720)) for _ in range(30)]
            errors.append(np.linalg.norm((np.mean(guesses, axis=0) - t) * [SCREEN_W, SCREEN_H]))
        self.assertLess(max(errors), 40)

    def test_blink_returns_none(self):
        face = fake_face((0.5, 0.5), np.random.default_rng(0))
        face[159] = face[145] = face[386] = face[374] = P(x=0.5, y=0.5)
        self.assertIsNone(eye_features(face, 1280, 720))

    def test_head_position_direction(self):
        face = [P(x=0.5, y=0.5) for _ in range(478)]
        face[33], face[263] = P(x=0.4, y=0.4), P(x=0.6, y=0.4)
        face[1] = P(x=0.52, y=0.5)                 # nose right of and below the eyes
        across, down = head_position(face, 1280, 720)
        self.assertGreater(across, 0)
        self.assertGreater(down, 0)


# --- Smoothing and head fine-tuning -----------------------------------------

class SmoothingTests(unittest.TestCase):
    def test_reduces_jitter_and_follows_jumps(self):
        rng = np.random.default_rng(0)
        smoother, t, out = GazeSmoother(jump_distance=150), 0, []
        for spot, frames in [((400, 400), 60), ((1000, 400), 30)]:
            for _ in range(frames):
                t += 1 / 30
                out.append(smoother.update(*(np.array(spot) + rng.normal(0, 60, 2)), t))
        resting = np.array(out[20:60])
        wobble = np.mean(np.linalg.norm(resting - resting.mean(axis=0), axis=1))
        self.assertLess(wobble, 30)                                # raw jitter is ~75
        self.assertLess(abs(out[70][0] - 1000), 100)              # caught up within 10 frames


class AimTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.aim = aim.Aim(jitter=60)
        self.t = 0

    def step(self, gaze, head, fine=True):
        self.t += 1 / 30
        noisy = (gaze[0] + self.rng.normal(0, 60), gaze[1] + self.rng.normal(0, 60))
        return self.aim.update(noisy, head, self.t, fine)

    def test_locks_and_stops_wobbling(self):
        points = [self.step((500, 400), (0, 0.6)) for _ in range(45)]
        self.assertTrue(self.aim.locked)
        self.assertEqual(len(set(points[-10:])), 1)

    def test_head_nudges_while_locked(self):
        for _ in range(45):
            self.step((500, 400), (0, 0.6))
        anchor = self.aim.anchor
        for _ in range(20):
            # Eyes shift ~150 pt as the head turns: must not unlock.
            p = self.step((350, 400), (0.02, 0.6))
        self.assertTrue(self.aim.locked)
        self.assertAlmostEqual(p[0] - anchor[0], 0.02 * aim.HEAD_GAIN_ACROSS, delta=5)

    def test_big_gaze_jump_unlocks(self):
        for _ in range(45):
            self.step((500, 400), (0, 0.6))
        for _ in range(12):
            p = self.step((1200, 700), (0, 0.6))
        self.assertFalse(self.aim.locked)
        self.assertLess(abs(p[0] - 1200), 100)

    def test_off_never_locks(self):
        for _ in range(45):
            self.step((500, 400), (0, 0.6), fine=False)
        self.assertFalse(self.aim.locked)


# --- Safety -----------------------------------------------------------------

class SafetyTests(unittest.TestCase):
    def make_switch(self):
        switch = control.OnOffSwitch.__new__(control.OnOffSwitch)   # no real listener
        switch.enabled = switch.head_fine_tune = False
        switch.ctrl_down = switch.option_down = False
        switch.last_key_time = 0.0
        return switch

    def test_hotkeys(self):
        from pynput import keyboard
        K = keyboard.Key
        switch = self.make_switch()
        switch._pressed(keyboard.KeyCode.from_vk(5))               # G alone: nothing
        self.assertFalse(switch.enabled)
        switch._pressed(K.ctrl)
        switch._pressed(K.alt)
        switch._pressed(keyboard.KeyCode.from_vk(5))               # Ctrl+Option+G
        self.assertTrue(switch.enabled)
        switch._pressed(keyboard.KeyCode.from_char("©"))           # Option+G as a character
        self.assertFalse(switch.enabled)
        switch._pressed(keyboard.KeyCode.from_vk(4))               # Ctrl+Option+H
        self.assertTrue(switch.head_fine_tune)

    def test_failsafe_settings(self):
        self.assertTrue(pyautogui.FAILSAFE)
        self.assertEqual(pyautogui.PAUSE, 0)

    def test_gaze_never_reaches_corners(self):
        with FakeMouse() as mouse:
            pointer = control.Pointer()
            pointer.move_to(-50, -50)
            pointer.move_to(99999, 99999)
        self.assertEqual(mouse.moves, [(1, 1), (SCREEN_W - 2, SCREEN_H - 2)])

    def test_failsafe_stops_when_pointer_in_corner(self):
        with FakeMouse() as mouse:
            mouse.position = [0, 0]
            with self.assertRaises(pyautogui.FailSafeException):
                control.Pointer().move_to(500, 500)


# --- Clicking (the control loop, scripted frame by frame) -------------------

class ClickTests(unittest.TestCase):
    def test_pinch_clicks_frozen_spot_with_guards(self):
        frame = [0]
        gaze = {}

        def script(i):          # frame -> (gaze x fraction, pinch ratio)
            if i < 20:  return 0.3, 0.8      # look left, hand open
            if i < 23:  return 0.3 + 0.1 * (i - 19), 0.35   # fingers closing, gaze drifts
            if i < 40:  return 0.6, 0.1      # pinched
            if i < 70:  return 0.6, 0.8      # open: pointer moves on
            if i < 80:  return 0.6, 0.1      # pinch while "typing": ignored
            if i < 90:  return 0.6, 0.8
            if i < 100: return 0.6, 0.1      # pinch with control off: ignored
            return 0.6, 0.8

        keys = []

        class Tracker:
            def read(self):
                frame[0] += 1
                x, ratio = script(frame[0])
                gaze["now"] = (x, 0.5)
                if frame[0] == 90:
                    switch.enabled = False
                if frame[0] >= 110:
                    keys.append(ord("q"))
                return tracking.Snapshot(np.zeros((360, 640, 3), np.uint8),
                                         P(face_landmarks=[]), fake_hand(ratio))

        class Switch:
            works, enabled, head_fine_tune = True, False, False

            def typed_recently(self, seconds):
                return 70 <= frame[0] < 80

        class Screen:
            width, height = SCREEN_W, SCREEN_H

            def to_screen(self, p):
                return p[0] * SCREEN_W, p[1] * SCREEN_H

        switch = Switch()
        patches = fake_windows(keys) + [
            mock.patch.object(glance, "read_face", lambda snap, model: (gaze["now"], (0.0, 0.6))),
            mock.patch.object(glance, "time", P(monotonic=lambda: frame[0] / 30)),
        ]
        with FakeMouse() as mouse:
            for p in patches:
                p.start()
            try:
                with self.assertRaises(calibration.Quit):
                    glance.control(Screen(), Tracker(), None, aim.Aim(60), switch)
            finally:
                for p in patches:
                    p.stop()
        self.assertEqual(len(mouse.clicks), 1)                       # guards held
        click_x = mouse.clicks[0][0] if mouse.clicks[0][0] is not None else mouse.position[0]
        self.assertLess(abs(click_x - 0.3 * SCREEN_W), 30)           # the spot before closing


# --- Whole program ----------------------------------------------------------

class FullRunTest(unittest.TestCase):
    def test_calibrate_check_practice_control(self):
        rng = np.random.default_rng(2)
        random.seed(2)
        state = {"target": (0.5, 0.5)}
        keys = []
        clock = FakeClock()

        class Tracker:
            def read(self):
                return tracking.Snapshot(np.zeros((720, 1280, 3), np.uint8),
                                         P(face_landmarks=[fake_face(state["target"], rng)]), NO_HAND)

            def close(self):
                pass

        class Switch:
            works, enabled, head_fine_tune = True, False, False

            def stop(self):
                pass

        real_look_at, real_intro = calibration.look_at, calibration.intro
        real_results, real_practice, real_control = glance.show_results, glance.practice, glance.control

        def look_at(screen, tracker, target):
            state["target"] = target
            return real_look_at(screen, tracker, target)

        def intro(*a):
            keys[:] = [32]
            return real_intro(*a)

        def results(*a):
            keys[:] = [32]
            return real_results(*a)

        def practice(*a):
            keys[:] = [255] * 60 + [32]
            return real_practice(*a)

        def control_(*a):
            state["target"] = (0.2, 0.8)
            keys[:] = [255] * 60 + [ord("q")]
            return real_control(*a)

        patches = fake_windows(keys) + [
            mock.patch.object(calibration, "look_at", look_at),
            mock.patch.object(calibration, "intro", intro),
            mock.patch.object(calibration, "time", clock),
            mock.patch.object(glance, "time", clock),
            mock.patch.object(glance, "Tracker", Tracker),
            mock.patch.object(glance, "OnOffSwitch", Switch),
            mock.patch.object(glance, "show_results", results),
            mock.patch.object(glance, "practice", practice),
            mock.patch.object(glance, "control", control_),
            mock.patch("builtins.print"),
        ]
        with FakeMouse() as mouse:
            for p in patches:
                p.start()
            try:
                glance.main()
            finally:
                for p in patches:
                    p.stop()
        self.assertGreater(len(mouse.moves), 10)
        last = np.mean(mouse.moves[-10:], axis=0)
        self.assertLess(np.linalg.norm(last - [0.2 * SCREEN_W, 0.8 * SCREEN_H]), 60)


if __name__ == "__main__":
    unittest.main()
