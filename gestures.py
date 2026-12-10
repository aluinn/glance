"""
Hand gestures, like Apple Vision Pro:

- Tap (pinch and let go)          -> click, when you let go
- Two quick taps                  -> double-click (three -> triple-click)
- Pinch, then move your hand
  up or down while still pinched  -> scroll, like dragging the page

Why click on *release*? At the moment you pinch, Glance can't know yet
whether you're tapping or starting to scroll. So it waits until you let go:
if your hand didn't move much, it was a tap.
"""

import math

from pinch import PinchDetector

DOUBLE_TAP_SECONDS = 0.7      # a second tap within this time = double-click
SCROLL_START = 0.25           # hand must move this many palm-lengths to scroll
SCROLL_LINES_PER_PALM = 15    # lines scrolled per palm-length of hand movement
SCROLL_DIRECTION = 1          # 1 = "drag the page" like a touchscreen; -1 flips it
HAND_SMOOTHING = 0.5          # 0-1; smaller = steadier but laggier hand position


class Gestures:
    def __init__(self):
        self.pinch = PinchDetector()
        self.was_pinching = False
        self.scrolling = False
        self.start_y = None          # hand height when the pinch began
        self.last_y = None           # hand height last frame (while scrolling)
        self.hand_y = None           # smoothed hand height
        self.leftover = 0.0          # part-lines of scrolling not yet sent
        self.last_tap_time = -math.inf
        self.tap_count = 0

    def tap_pending(self, now):
        """True just after a tap, while a second tap would still count as a
        double-click. The pointer stays frozen meanwhile so both land together."""
        return now - self.last_tap_time < DOUBLE_TAP_SECONDS

    def update(self, hand_result, now, width, height):
        """Call once per frame. Returns a list of events:
        ("click", 1/2/3) or ("scroll", lines)."""
        events = []
        started = self.pinch.update(hand_result)
        place = _pinch_place(hand_result, width, height)   # None if no hand
        if place is not None:
            y, palm = place
            self.hand_y = y if self.hand_y is None else self.hand_y + HAND_SMOOTHING * (y - self.hand_y)

        if started and place is not None:
            self.start_y = self.hand_y
            self.scrolling = False
            self.leftover = 0.0

        elif self.pinch.pinching and place is not None and self.start_y is not None:
            # Measured in palm-lengths, so it works at any distance from the camera.
            if not self.scrolling and abs(self.hand_y - self.start_y) / palm > SCROLL_START:
                self.scrolling = True
                self.last_y = self.hand_y      # start scrolling from here, no jump
            if self.scrolling:
                lines = SCROLL_DIRECTION * SCROLL_LINES_PER_PALM * (self.hand_y - self.last_y) / palm
                lines += self.leftover
                whole = int(lines)             # only whole lines can be sent...
                self.leftover = lines - whole  # ...keep the rest for next time
                self.last_y = self.hand_y
                if whole:
                    events.append(("scroll", whole))

        released = self.was_pinching and not self.pinch.pinching
        if released:
            # A tap only counts if you let go with your hand in view (not if
            # your hand left the camera) and you weren't scrolling.
            if place is not None and not self.scrolling:
                if self.tap_pending(now) and self.tap_count < 3:
                    self.tap_count += 1
                else:
                    self.tap_count = 1
                self.last_tap_time = now
                events.append(("click", self.tap_count))
            self.scrolling = False
            self.start_y = None

        self.was_pinching = self.pinch.pinching
        return events


def _pinch_place(hand_result, width, height):
    """(height of the pinch point, palm length), both in pixels, or None."""
    if not hand_result.hand_landmarks:
        return None
    hand = hand_result.hand_landmarks[0]
    y = (hand[4].y + hand[8].y) / 2 * height
    palm = math.dist((hand[0].x * width, hand[0].y * height),
                     (hand[9].x * width, hand[9].y * height))
    return y, max(palm, 1.0)
