"""
Webcam + MediaPipe: grabs pictures from the webcam and finds your face and
hand in each one. (This is the stage 1 code, moved into its own file.)

Privacy: each picture lives only in memory until the next one arrives.
Nothing is ever written to disk.
"""

import time

import cv2                      # OpenCV: reads the webcam and draws on images
import mediapipe as mp          # MediaPipe: finds faces and hands in images
from mediapipe.tasks.python import BaseOptions, vision

CAMERA_INDEX = 0                # 0 = the built-in webcam
FACE_MODEL = "models/face_landmarker.task"
HAND_MODEL = "models/hand_landmarker.task"

# The face model gives 478 points. Points 468-477 are the irises:
# 468 is the centre of one iris and 469-472 are its edge; 473 is the centre
# of the other iris and 474-477 are its edge.
IRIS_CENTERS = [468, 473]
IRIS_EDGES = [469, 470, 471, 472, 474, 475, 476, 477]

# The hand model gives 21 points per hand (0 = wrist, 4 = thumb tip,
# 8 = index fingertip, ...). These pairs say which points to join with lines.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index finger
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle finger
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),  # little finger
    (0, 17),                                 # palm edge
]

# Colours are in Blue-Green-Red order (an OpenCV quirk).
GREEN = (0, 255, 0)
CYAN = (255, 255, 0)
WHITE = (255, 255, 255)
ORANGE = (0, 165, 255)
RED = (0, 0, 255)
GREY = (130, 130, 130)


class Snapshot:
    """One webcam picture plus what MediaPipe found in it."""

    def __init__(self, frame, face_result, hand_result):
        self.frame = frame                  # the (mirrored) picture
        self.face_result = face_result
        self.hand_result = hand_result
        # The 478 face points, or None if no face was found.
        self.face = face_result.face_landmarks[0] if face_result.face_landmarks else None


class Tracker:
    """Opens the webcam and the two MediaPipe models."""

    def __init__(self):
        self.camera = cv2.VideoCapture(CAMERA_INDEX)
        if not self.camera.isOpened():
            raise RuntimeError(
                "Couldn't open the webcam. Check System Settings > Privacy & "
                "Security > Camera and allow your Terminal app.")

        # VIDEO mode tells MediaPipe the pictures come from a video, so it
        # can follow you from one picture to the next (faster, steadier).
        self.face = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=FACE_MODEL),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
            )
        )
        self.hands = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=HAND_MODEL),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
            )
        )
        self.start = time.monotonic()
        self.last_timestamp = -1

    def read(self):
        """Take one picture and analyse it. Returns a Snapshot, or None if the
        camera didn't deliver a picture this time."""
        ok, frame = self.camera.read()
        if not ok:
            return None

        frame = cv2.flip(frame, 1)          # mirror, so left is left

        # MediaPipe wants RGB colour order; OpenCV uses BGR. Convert.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode needs a timestamp in milliseconds that always increases.
        timestamp = int((time.monotonic() - self.start) * 1000)
        timestamp = max(timestamp, self.last_timestamp + 1)
        self.last_timestamp = timestamp

        return Snapshot(frame,
                        self.face.detect_for_video(image, timestamp),
                        self.hands.detect_for_video(image, timestamp))

    def close(self):
        self.camera.release()
        self.face.close()
        self.hands.close()


def to_pixels(point, width, height):
    """MediaPipe gives positions as fractions (0.0-1.0) of the image size.
    Multiply by the image size to get pixel positions for drawing."""
    return int(point.x * width), int(point.y * height)


def draw_irises(frame, face_result):
    height, width = frame.shape[:2]
    for face in face_result.face_landmarks:
        for i in IRIS_EDGES:
            cv2.circle(frame, to_pixels(face[i], width, height), 1, CYAN, -1)
        for i in IRIS_CENTERS:
            cv2.circle(frame, to_pixels(face[i], width, height), 3, GREEN, -1)


def draw_hands(frame, hand_result, pinching=False):
    height, width = frame.shape[:2]
    for hand in hand_result.hand_landmarks:
        points = [to_pixels(p, width, height) for p in hand]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, points[a], points[b], WHITE, 2)
        for i, p in enumerate(points):
            # Thumb tip (4) and index tip (8) are the pinch fingers: highlight.
            colour = ORANGE if i in (4, 8) else GREEN
            if pinching and i in (4, 8):
                colour = RED
            cv2.circle(frame, p, 6 if i in (4, 8) else 3, colour, -1)


def annotated(snapshot, pinching=False):
    """A copy of the webcam picture with irises and hand drawn on it."""
    frame = snapshot.frame.copy()
    draw_irises(frame, snapshot.face_result)
    draw_hands(frame, snapshot.hand_result, pinching)
    return frame
