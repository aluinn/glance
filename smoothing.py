"""
Smoothing the gaze point.

The raw gaze guess jumps around even when your eyes are still (that's the
"jitter" the accuracy check measured). Simply averaging would steady it,
but it would also make the cursor slow to follow when you look somewhere
new. So this smoother has two speeds:

- Resting: while new guesses stay near the current point, it averages
  heavily (it takes ~1/4 second to fully move), so the jitter mostly
  cancels out.
- Jumping: when several guesses in a row land far away, your eyes really
  have moved. It then catches up fast (~1/20 second) until it arrives.

Eyes naturally move in exactly this way: they rest on something, then jump.
"""

import math

REST_SECONDS = 0.25      # how sluggish the dot is while your eyes rest
JUMP_SECONDS = 0.05      # how quickly it catches up after a real jump
JUMP_FRAMES = 3          # frames in a row that must be far away to count as a jump


class GazeSmoother:
    def __init__(self, jump_distance=120):
        # How far (in screen points) a guess must land to count as "far".
        # It should be bigger than the normal jitter, or jitter would count.
        self.jump_distance = jump_distance
        self.point = None
        self.last_time = None
        self.far_frames = 0
        self.jumping = False

    def reset(self):
        self.point = None

    def update(self, x, y, now):
        """Feed one raw guess (in points) and the time; returns the smoothed point."""
        if self.point is None:
            self.point, self.last_time = (x, y), now
            return self.point

        gap = math.dist((x, y), self.point)
        self.far_frames = self.far_frames + 1 if gap > self.jump_distance else 0
        if self.far_frames >= JUMP_FRAMES:
            self.jumping = True
        elif gap < self.jump_distance / 2:
            self.jumping = False          # arrived: back to calm averaging

        # How much of the way towards the new guess to move this frame.
        # Based on time, so it behaves the same at 20 or 30 frames a second.
        elapsed = max(now - self.last_time, 1e-3)
        settle = JUMP_SECONDS if self.jumping else REST_SECONDS
        share = 1 - math.exp(-elapsed / settle)

        px, py = self.point
        self.point = (px + share * (x - px), py + share * (y - py))
        self.last_time = now
        return self.point
