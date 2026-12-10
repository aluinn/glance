"""
Pinch detection (stage 2 code, moved into its own file).

The "pinch ratio" is the thumb-to-index gap divided by the palm size, so it
doesn't change when your hand moves nearer to or further from the camera.
Open hand: roughly 0.6-1.0. Pinched: roughly 0.1-0.2.
"""

import math

PINCH_START = 0.25     # ratio must drop below this to start a pinch...
PINCH_END = 0.40       # ...and rise above this to end it (the gap stops flicker)
CONFIRM_FRAMES = 2     # frames in a row needed before changing state
HAND_LOST_FRAMES = 10  # ~1/3 second: how long a missing hand can be ignored


class PinchDetector:
    """Remembers whether you're pinching, and reports the moment a pinch
    starts. It fires once per pinch: you must open your fingers past
    PINCH_END before another pinch can count."""

    def __init__(self):
        self.pinching = False
        self.frames_disagreeing = 0   # how long the hand has looked different
        self.ratio = None             # latest measurement, for display
        self.frames_missing = 0       # how long the hand has been out of view

    def update(self, hand_result):
        """Call once per frame. Returns True only on the frame a pinch begins."""
        if not hand_result.hand_world_landmarks:
            # No hand visible. Tracking sometimes drops out for a frame or
            # two, so only forget the pinch once the hand has been gone a
            # while. Otherwise a blip mid-pinch would cause a second click.
            self.frames_missing += 1
            self.ratio = None
            if self.frames_missing >= HAND_LOST_FRAMES:
                self.pinching = False
                self.frames_disagreeing = 0
            return False
        self.frames_missing = 0

        # "World" landmarks are 3D positions in metres, centred on the hand.
        hand = hand_result.hand_world_landmarks[0]
        gap = distance(hand[4], hand[8])        # thumb tip to index tip
        palm = distance(hand[0], hand[9])       # wrist to middle-finger base
        self.ratio = gap / palm

        # What does this one frame say? Using two thresholds means that
        # between PINCH_START and PINCH_END we simply keep the current state.
        if self.pinching:
            looks_different = self.ratio > PINCH_END
        else:
            looks_different = self.ratio < PINCH_START

        if not looks_different:
            self.frames_disagreeing = 0
            return False

        self.frames_disagreeing += 1
        if self.frames_disagreeing < CONFIRM_FRAMES:
            return False                         # wait for another frame

        self.pinching = not self.pinching
        self.frames_disagreeing = 0
        return self.pinching                     # True only when a pinch starts


def distance(a, b):
    """Straight-line 3D distance between two landmarks."""
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)
