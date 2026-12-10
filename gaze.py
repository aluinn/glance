"""
Gaze: turning eye positions into a point on the screen.

Two steps:
1. eye_features() boils each webcam picture down to three numbers:
   - h: how far left/right the irises sit between the eye corners
   - v: how far up/down the irises sit
   - o: how open the eyes are (eyelids lift when you look up)
2. GazeModel learns, from calibration, a formula that turns (h, v, o) into
   a screen position. It's a smooth curved formula (a "quadratic"), fitted
   with a little caution built in ("ridge") so it doesn't over-react.

The formula only works for the head position you calibrated in. Move your
head a lot and it needs recalibrating.
"""

import numpy as np

# Face landmark numbers for each eye. "Outer"/"inner" are the eye corners,
# "top"/"bottom" the middle of the upper/lower eyelid.
EYES = [
    dict(outer=33, inner=133, top=159, bottom=145, iris=468),
    dict(outer=263, inner=362, top=386, bottom=374, iris=473),
]
# The far corners of the two eyes, used to find "level" for your face.
FACE_LEFT, FACE_RIGHT = 33, 263

BLINK_OPENNESS = 0.10   # eyes more closed than this = a blink, ignore it


def eye_features(face, frame_width, frame_height):
    """Returns [h, v, o] averaged over both eyes, or None during a blink."""

    def point(i):
        # Convert to pixels so left/right and up/down use the same units.
        return np.array([face[i].x * frame_width, face[i].y * frame_height])

    # A line across the face from eye corner to eye corner. Measuring along
    # and across this line means tilting your head doesn't confuse things.
    across = point(FACE_RIGHT) - point(FACE_LEFT)
    across /= np.linalg.norm(across)
    down = np.array([-across[1], across[0]])

    h_values, v_values, openness = [], [], []
    for eye in EYES:
        corner_a, corner_b = point(eye["outer"]), point(eye["inner"])
        centre = (corner_a + corner_b) / 2
        width = np.linalg.norm(corner_b - corner_a)
        offset = point(eye["iris"]) - centre
        # Divide by eye width so the numbers don't change with distance.
        h_values.append(offset @ across / width)
        v_values.append(offset @ down / width)
        openness.append(np.linalg.norm(point(eye["top"]) - point(eye["bottom"])) / width)

    o = float(np.mean(openness))
    if o < BLINK_OPENNESS:
        return None
    return [float(np.mean(h_values)), float(np.mean(v_values)), o]


def remove_outliers(samples, limit=3.0):
    """Drop samples far from the typical value: glances away, half-blinks,
    tracking glitches. Uses the median, which a few bad values can't drag."""
    if len(samples) < 5:
        return samples
    data = np.asarray(samples)
    median = np.median(data, axis=0)
    spread = np.median(np.abs(data - median), axis=0) * 1.4826 + 1e-6
    keep = np.all(np.abs(data - median) / spread < limit, axis=1)
    return [s for s, k in zip(samples, keep) if k]


def _terms(features):
    """The ingredients of the formula: h, v, their curves and mix, and o."""
    h, v, o = np.asarray(features, dtype=float).T
    return np.column_stack([h, v, h * v, h * h, v * v, o])


class GazeModel:
    RIDGE = 1.0   # how cautious the fit is; bigger = smoother, less precise

    def fit(self, features, targets):
        """features: list of [h, v, o]. targets: matching screen positions as
        fractions (0-1) of screen width and height."""
        terms = _terms(features)
        # Rescale each ingredient to a similar size so the caution applies
        # evenly to all of them.
        self.mean = terms.mean(axis=0)
        self.scale = terms.std(axis=0) + 1e-9
        design = self._design(terms)
        caution = self.RIDGE * np.eye(design.shape[1])
        caution[0, 0] = 0          # don't hold back the constant term
        self.weights = np.linalg.solve(design.T @ design + caution,
                                       design.T @ np.asarray(targets, dtype=float))

    def _design(self, terms):
        scaled = (terms - self.mean) / self.scale
        return np.column_stack([np.ones(len(scaled)), scaled])

    def predict(self, feature):
        """Returns (x, y) as fractions of the screen size."""
        x, y = self._design(_terms([feature]))[0] @ self.weights
        return float(x), float(y)


NOSE_TIP = 1


def head_position(face, frame_width, frame_height):
    """Where your nose tip sits relative to your eyes, as [across, down].
    Turning your head right moves the nose right of the eyes' midpoint;
    nodding down moves it lower. Divided by the eye spacing, so it doesn't
    change with distance. Only *changes* in these numbers are used."""

    def point(i):
        return np.array([face[i].x * frame_width, face[i].y * frame_height])

    left, right = point(FACE_LEFT), point(FACE_RIGHT)
    spacing = np.linalg.norm(right - left)
    across = (right - left) / spacing
    down = np.array([-across[1], across[0]])
    offset = point(NOSE_TIP) - (left + right) / 2
    return float(offset @ across / spacing), float(offset @ down / spacing)
