"""
Glance — control your Mac with your eyes and a pinch.

STAGE 1: Show the webcam with irises and hand landmarks drawn on it.

How to run (from the glance folder, in Terminal):
    .venv/bin/python glance.py
Press Q or Esc in the video window to quit.

Privacy: video frames live only in memory, one at a time. Nothing is saved.
"""

import time

import cv2                      # OpenCV: reads the webcam and draws on images
import mediapipe as mp          # MediaPipe: finds faces and hands in images
from mediapipe.tasks.python import BaseOptions, vision

# --- Settings -------------------------------------------------------------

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


def make_detectors():
    """Load the two MediaPipe models. VIDEO mode tells MediaPipe the frames
    come from a video, so it can track between frames (faster, steadier)."""
    face = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=FACE_MODEL),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
        )
    )
    hands = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=HAND_MODEL),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
        )
    )
    return face, hands


def to_pixels(point, width, height):
    """MediaPipe gives positions as fractions (0.0-1.0) of the image size.
    Multiply by the image size to get pixel positions for drawing."""
    return int(point.x * width), int(point.y * height)


def draw_irises(frame, face_result):
    height, width = frame.shape[:2]
    for face in face_result.face_landmarks:   # a list of faces (we allow 1)
        for i in IRIS_EDGES:
            cv2.circle(frame, to_pixels(face[i], width, height), 1, CYAN, -1)
        for i in IRIS_CENTERS:
            cv2.circle(frame, to_pixels(face[i], width, height), 3, GREEN, -1)


def draw_hands(frame, hand_result):
    height, width = frame.shape[:2]
    for hand in hand_result.hand_landmarks:
        points = [to_pixels(p, width, height) for p in hand]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, points[a], points[b], WHITE, 2)
        for i, p in enumerate(points):
            # Thumb tip (4) and index tip (8) are the pinch fingers: highlight.
            colour = ORANGE if i in (4, 8) else GREEN
            cv2.circle(frame, p, 6 if i in (4, 8) else 3, colour, -1)


def main():
    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        print("Couldn't open the webcam. Check System Settings > Privacy & "
              "Security > Camera and allow your Terminal app.")
        return

    face, hands = make_detectors()
    start = time.monotonic()
    print("Glance stage 1 running. Press Q or Esc in the video window to quit.")

    try:
        while True:
            ok, frame = camera.read()        # grab one picture from the webcam
            if not ok:
                continue

            # Flip left-right so it behaves like a mirror.
            frame = cv2.flip(frame, 1)

            # MediaPipe wants RGB colour order; OpenCV uses BGR. Convert.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            # VIDEO mode needs a steadily increasing timestamp in milliseconds.
            timestamp_ms = int((time.monotonic() - start) * 1000)
            face_result = face.detect_for_video(image, timestamp_ms)
            hand_result = hands.detect_for_video(image, timestamp_ms)

            draw_irises(frame, face_result)
            draw_hands(frame, hand_result)

            status = (f"face: {'yes' if face_result.face_landmarks else 'no'}   "
                      f"hand: {'yes' if hand_result.hand_landmarks else 'no'}")
            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, GREEN, 2)

            cv2.imshow("Glance", frame)
            key = cv2.waitKey(1) & 0xFF      # also lets the window refresh
            if key in (ord("q"), 27):        # 27 is the Esc key
                break
    finally:
        # Always release the camera, even if something goes wrong.
        camera.release()
        cv2.destroyAllWindows()
        face.close()
        hands.close()


if __name__ == "__main__":
    main()
