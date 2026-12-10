"""
Aim: decides where the pointer goes, from your gaze and (optionally) your
head.

Without head fine-tuning, the pointer simply follows the smoothed gaze.

With head fine-tuning ("eyes jump, head fine-tunes"):
1. When you look somewhere new, the pointer follows your gaze there.
2. Once your eyes have rested for LOCK_SECONDS, the pointer LOCKS. From
   then on, eye jitter is ignored completely, so the pointer stops wobbling.
3. While locked, small head turns and nods nudge the pointer. Head tracking
   is much steadier than eye tracking, so this lets you hit small targets.
4. When your gaze lands clearly somewhere else (further than
   unlock_distance, for several frames in a row), it unlocks and jumps.
"""

import math

from smoothing import JUMP_FRAMES, GazeSmoother

LOCK_SECONDS = 0.3       # how long your eyes must rest before the pointer locks
HEAD_GAIN_ACROSS = 4000  # pointer points per unit of head turn (left/right)
HEAD_GAIN_DOWN = 4000    # pointer points per unit of head nod (up/down)
HEAD_SMOOTH_SECONDS = 0.08


class Aim:
    def __init__(self, jitter):
        # A real eye jump must be clearly bigger than the measured jitter.
        self.smoother = GazeSmoother(jump_distance=max(100, 2.5 * jitter))
        # Unlocking needs an even bigger move: turning your head also shifts
        # your eyes in their sockets a little, which mustn't count as a jump.
        self.unlock_distance = max(250, 4 * jitter)
        self.reset()

    def reset(self):
        self.smoother.reset()
        self.locked = False
        self.anchor = None          # where the pointer locked
        self.head_start = None      # head position at the moment of locking
        self.head = None            # smoothed head position
        self.resting_since = None
        self.far_frames = 0
        self.last_time = None

    def update(self, gaze, head, now, fine_tune):
        """gaze: raw gaze point (x, y). head: from gaze.head_position.
        Returns where the pointer should be."""
        smooth = self.smoother.update(*gaze, now)
        self._smooth_head(head, now)

        if not fine_tune:
            self.locked = False
            self.resting_since = None
            return smooth

        if self.locked:
            # Has your gaze clearly gone somewhere else?
            far = math.dist(gaze, self.anchor) > self.unlock_distance
            self.far_frames = self.far_frames + 1 if far else 0
            if self.far_frames >= JUMP_FRAMES:
                self.locked = False
                self.resting_since = None
                return smooth
            # Still locked: start from the lock point, add the head nudge.
            return (self.anchor[0] + HEAD_GAIN_ACROSS * (self.head[0] - self.head_start[0]),
                    self.anchor[1] + HEAD_GAIN_DOWN * (self.head[1] - self.head_start[1]))

        # Not locked: follow the gaze, and lock once the eyes have rested.
        if self.smoother.jumping:
            self.resting_since = None
        elif self.resting_since is None:
            self.resting_since = now
        elif now - self.resting_since >= LOCK_SECONDS:
            self.locked = True
            self.anchor = smooth
            self.head_start = self.head
            self.far_frames = 0
        return smooth

    def _smooth_head(self, head, now):
        if self.head is None or self.last_time is None:
            self.head = head
        else:
            share = 1 - math.exp(-max(now - self.last_time, 1e-3) / HEAD_SMOOTH_SECONDS)
            self.head = tuple(old + share * (new - old) for old, new in zip(self.head, head))
        self.last_time = now
