"""
Full-screen calibration and accuracy check.

Calibration: 9 dots in a 3x3 grid, shown one at a time in random order.
For each dot we wait a moment for your eyes to land on it, then record your
eye numbers for about a second. From those we fit the GazeModel.

Accuracy check: 7 *different* dots. We predict where you're looking and
compare it with where the dot really was. Using new dots matters: testing
on the calibration dots themselves would flatter the result.
"""

import random
import time

import cv2
import numpy as np
import pyautogui                 # only used here to read the screen size

from gaze import GazeModel, eye_features, remove_outliers
from tracking import GREEN, GREY, RED, WHITE, annotated

WINDOW = "Glance"
BACKGROUND = 30                  # dark grey

CAL_POINTS = [(x, y) for y in (0.1, 0.5, 0.9) for x in (0.1, 0.5, 0.9)]
TEST_POINTS = [(0.3, 0.25), (0.7, 0.25), (0.5, 0.5), (0.3, 0.75), (0.7, 0.75),
               (0.15, 0.5), (0.85, 0.5)]

SETTLE_SECONDS = 0.9     # time for your eyes to reach the dot (not recorded)
RECORD_SECONDS = 1.0     # time spent recording at each dot
MIN_SAMPLES = 10         # fewer good samples than this and the dot is skipped
GIVE_UP_SECONDS = 5.0    # stop waiting at a dot after this long


class Quit(Exception):
    """Raised when you press Q or Esc, to leave from anywhere."""


class Screen:
    """A full-screen window we can draw on. Sizes are in screen points, the
    same units macOS (and later the mouse) uses."""

    def __init__(self):
        self.width, self.height = pyautogui.size()
        # Where on the real screen our picture appears (left, top, width,
        # height). Normally the whole screen, but we check, in case macOS
        # shrinks it (e.g. to keep clear of a camera notch).
        self.area = (0, 0, self.width, self.height)
        self.open()

    def open(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def blank(self):
        return np.full((self.height, self.width, 3), BACKGROUND, np.uint8)

    def show(self, image):
        """Display the image and return the key pressed (if any)."""
        cv2.imshow(WINDOW, image)
        key = check_keys()
        self._measure_area()
        return key

    def _measure_area(self):
        left, top, width, height = cv2.getWindowImageRect(WINDOW)
        if width <= 0 or height <= 0:
            return                      # not known yet
        # The picture keeps its shape, so it may not fill the window exactly:
        # work out its size and centre it.
        scale = min(width / self.width, height / self.height)
        shown_w, shown_h = self.width * scale, self.height * scale
        self.area = (left + (width - shown_w) / 2, top + (height - shown_h) / 2,
                     shown_w, shown_h)

    def to_pixels(self, point):
        """Screen fraction (0-1) -> position in our picture."""
        return int(point[0] * self.width), int(point[1] * self.height)

    def to_screen(self, point):
        """Screen fraction (0-1) -> real screen position, for the pointer."""
        left, top, width, height = self.area
        return left + point[0] * width, top + point[1] * height

    def close(self):
        cv2.destroyWindow(WINDOW)
        for _ in range(5):              # give macOS a moment to remove it
            cv2.waitKey(1)


def check_keys():
    """Let windows refresh and return the key pressed, if any. Q or Esc
    (27) quits from anywhere."""
    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27):
        raise Quit
    return key


def write(image, text, y, scale=0.9, colour=WHITE):
    """Write a line of text centred left-to-right at height y."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (w, _), _ = cv2.getTextSize(text, font, scale, 2)
    cv2.putText(image, text, ((image.shape[1] - w) // 2, y), font, scale, colour, 2)


def paste(canvas, picture, centre_x, top, width):
    """Shrink a webcam picture to `width` and paste it onto the canvas."""
    height = int(picture.shape[0] * width / picture.shape[1])
    small = cv2.resize(picture, (width, height))
    left = max(0, centre_x - width // 2)
    # Trim anything that would hang off the edge of the screen.
    fit_h = min(height, canvas.shape[0] - top)
    fit_w = min(width, canvas.shape[1] - left)
    if fit_h > 0 and fit_w > 0:
        canvas[top:top + fit_h, left:left + fit_w] = small[:fit_h, :fit_w]


def intro(screen, tracker):
    """Show the camera and instructions; wait for Space."""
    while True:
        snap = tracker.read()
        if snap is None:
            continue
        img = screen.blank()
        write(img, "Glance calibration", 60, 1.3)
        write(img, "Sit as you normally would, about an arm's length from the screen.", 110)
        write(img, "Keep your head still. Follow each dot with your EYES only.", 150)
        paste(img, annotated(snap), screen.width // 2, 190, min(560, screen.width // 2))
        if snap.face is None:
            write(img, "I can't see your face - move into view of the camera", screen.height - 90, 0.9, RED)
        else:
            write(img, "Face found. Press SPACE to start.   (Q or Esc quits)", screen.height - 90, 0.9, GREEN)
        key = screen.show(img)
        if key == ord(" ") and snap.face is not None:
            return


def look_at(screen, tracker, target):
    """Show a dot at `target` and record eye numbers while you look at it.
    Returns the list of good samples."""
    x, y = screen.to_pixels(target)
    samples = []
    start = time.monotonic()
    while True:
        snap = tracker.read()
        elapsed = time.monotonic() - start
        recording = elapsed >= SETTLE_SECONDS

        img = screen.blank()
        if not recording:
            # A shrinking circle draws your eyes to the exact centre.
            radius = int(40 - 30 * elapsed / SETTLE_SECONDS)
            cv2.circle(img, (x, y), radius, WHITE, -1)
        else:
            cv2.circle(img, (x, y), 10, RED, -1)
            progress = min(1.0, (elapsed - SETTLE_SECONDS) / RECORD_SECONDS)
            cv2.ellipse(img, (x, y), (20, 20), -90, 0, 360 * progress, GREEN, 3)
        cv2.circle(img, (x, y), 2, (0, 0, 0), -1)      # tiny centre to aim at

        if snap is not None and snap.face is None:
            write(img, "I can't see your face", screen.height // 2 + 80, 1.0, RED)
        screen.show(img)

        if recording and snap is not None and snap.face is not None:
            height, width = snap.frame.shape[:2]
            features = eye_features(snap.face, width, height)
            if features is not None:            # None means a blink
                samples.append(features)

        done = elapsed >= SETTLE_SECONDS + RECORD_SECONDS and len(samples) >= MIN_SAMPLES * 2
        if done or elapsed >= SETTLE_SECONDS + GIVE_UP_SECONDS:
            return remove_outliers(samples)


def calibrate(screen, tracker):
    """Run the 9-dot calibration. Returns a fitted GazeModel, or None if too
    many dots failed (e.g. your face was out of view)."""
    intro(screen, tracker)
    points = CAL_POINTS[:]
    random.shuffle(points)          # random order, so you can't anticipate

    features, targets, used = [], [], 0
    for point in points:
        samples = look_at(screen, tracker, point)
        if len(samples) < MIN_SAMPLES:
            print(f"  dot at {point}: only {len(samples)} good samples, skipped")
            continue
        features += samples
        targets += [point] * len(samples)
        used += 1

    if used < 7:
        print(f"Calibration failed: only {used} of 9 dots worked. Try again.")
        return None
    model = GazeModel()
    model.fit(features, targets)
    print(f"Calibrated using {used} of 9 dots.")
    return model


def measure_accuracy(screen, tracker, model):
    """Show 7 new dots and compare predictions with the truth. Returns one
    result per dot: target, average prediction, error and spread (points)."""
    results = []
    for point in TEST_POINTS:
        samples = look_at(screen, tracker, point)
        if len(samples) < MIN_SAMPLES:
            continue
        target = np.array(screen.to_pixels(point), dtype=float)
        guesses = np.array([screen.to_pixels(model.predict(s)) for s in samples], dtype=float)
        average = guesses.mean(axis=0)
        results.append(dict(
            target=target,
            average=average,
            # Accuracy: how far the average guess is from the dot.
            error=float(np.linalg.norm(average - target)),
            # Precision: how much the guesses jump around their average.
            spread=float(np.sqrt(np.mean(np.sum((guesses - average) ** 2, axis=1)))),
        ))
    return results


def summarise(results, screen):
    """Plain-English verdict. Returns a list of lines."""
    if not results:
        return ["Accuracy check failed - couldn't see your eyes at the test dots."]
    errors = [r["error"] for r in results]
    spreads = [r["spread"] for r in results]
    mean_error, worst = float(np.mean(errors)), float(np.max(errors))
    mean_spread = float(np.mean(spreads))
    percent = 100 * mean_error / screen.width

    if mean_error < 60:
        verdict = "Good for a webcam: big targets (Dock icons, large buttons) are reachable."
    elif mean_error < 120:
        verdict = "Rough: fine for picking a screen region, too coarse for normal buttons."
    else:
        verdict = "Very rough: only good for which part of the screen you look at."

    return [
        f"Average error: {mean_error:.0f} points ({percent:.0f}% of screen width).  Worst dot: {worst:.0f} points.",
        f"Jitter: the dot wanders about {mean_spread:.0f} points even when your eyes are still.",
        verdict,
        "For scale: a menu-bar item is ~22 points tall, a Dock icon ~50-70.",
    ]


def show_results(screen, results, lines):
    """Draw each test dot (white ring) and where we guessed (red dot), joined
    by a line, with a faint circle showing the jitter. Wait for a key.
    Returns "continue" or "recalibrate"."""
    img = screen.blank()
    for r in results:
        target = tuple(int(v) for v in r["target"])
        average = tuple(int(np.clip(v, 0, 10000)) for v in r["average"])
        cv2.circle(img, average, max(3, int(r["spread"])), GREY, 1)
        cv2.line(img, target, average, GREY, 1)
        cv2.circle(img, target, 12, WHITE, 2)
        cv2.circle(img, average, 6, RED, -1)

    write(img, "Accuracy check", 50, 1.2)
    for i, line in enumerate(lines):
        write(img, line, 95 + 35 * i, 0.75)
    write(img, "White ring = where the dot was.  Red dot = where Glance thought you looked.",
          screen.height - 80, 0.7, GREY)
    write(img, "SPACE: continue     C: calibrate again     Q/Esc: quit",
          screen.height - 40, 0.8, GREEN)
    while True:
        key = screen.show(img)
        if key == ord(" "):
            return "continue"
        if key == ord("c"):
            return "recalibrate"
