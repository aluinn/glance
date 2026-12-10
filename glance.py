"""
Glance — control your Mac with your eyes and a pinch.

STAGE 1: Show the webcam with irises and hand landmarks drawn on it.
STAGE 2: Detect a thumb-to-index pinch and print "click" once per pinch.
STAGE 3: 9-dot calibration, an accuracy check, then a dot on screen that
         follows your gaze. (The real mouse is still not touched.)

How to run (from the glance folder, in Terminal):
    .venv/bin/python glance.py
Keys: Q or Esc quits, C recalibrates.

Privacy: video frames live only in memory, one at a time. Nothing is saved.
"""

import cv2

from calibration import (Quit, Screen, calibrate, measure_accuracy, paste,
                         show_results, summarise, write)
from gaze import eye_features
from pinch import PinchDetector
from tracking import CYAN, GREY, RED, Tracker, annotated


def follow_gaze(screen, tracker, model):
    """Draw a dot where you're looking, until you press C (returns) or Q."""
    pinch = PinchDetector()
    clicks = 0
    while True:
        snap = tracker.read()
        if snap is None:
            continue
        if pinch.update(snap.hand_result):
            clicks += 1
            print("click", clicks)

        img = screen.blank()
        # A faint 3x3 grid, to help judge where the dot is.
        for i in (1, 2):
            cv2.line(img, (screen.width * i // 3, 0), (screen.width * i // 3, screen.height), (45, 45, 45), 1)
            cv2.line(img, (0, screen.height * i // 3), (screen.width, screen.height * i // 3), (45, 45, 45), 1)

        if snap.face is None:
            write(img, "I can't see your face", screen.height // 2, 1.0, RED)
        else:
            height, width = snap.frame.shape[:2]
            features = eye_features(snap.face, width, height)
            if features is not None:                 # None means a blink
                x, y = screen.to_pixels(model.predict(features))
                # Keep the dot on screen even if the guess goes off the edge.
                x = min(max(x, 0), screen.width - 1)
                y = min(max(y, 0), screen.height - 1)
                cv2.circle(img, (x, y), 18, RED if pinch.pinching else CYAN, -1)

        # Small camera view in the bottom-right corner.
        paste(img, annotated(snap, pinch.pinching), screen.width - 140,
              screen.height - 200, 240)
        cv2.putText(img, f"Q/Esc: quit   C: recalibrate   clicks: {clicks}",
                    (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREY, 2)

        if screen.show(img) == ord("c"):
            return


def main():
    try:
        tracker = Tracker()
    except RuntimeError as problem:
        print(problem)
        return
    screen = Screen()
    print(f"Glance stage 3 running. Screen is {screen.width} x {screen.height} points.")
    try:
        while True:
            model = calibrate(screen, tracker)
            if model is None:
                continue                              # try calibration again
            results = measure_accuracy(screen, tracker, model)
            lines = summarise(results, screen)
            print("\n".join(["", "Accuracy check:"] + ["  " + line for line in lines]))
            for r in results:
                print(f"    dot at {r['target'].astype(int)}: off by {r['error']:.0f} pt, jitter {r['spread']:.0f} pt")
            if show_results(screen, results, lines) == "recalibrate":
                continue
            follow_gaze(screen, tracker, model)       # returns when you press C
    except Quit:
        pass
    finally:
        # Always release the camera, even if something goes wrong.
        tracker.close()
        screen.close()


if __name__ == "__main__":
    main()
