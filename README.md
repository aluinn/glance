# Glance

Control your Mac with your eyes and a pinch, using only the built-in webcam.
Look to move the cursor; touch thumb to index finger to click.

Built with OpenCV, MediaPipe (Face and Hand Landmarker) and PyAutoGUI.
All video is processed locally, frame by frame, and never saved.

## Setup

Needs Python 3.12 (MediaPipe doesn't support 3.14 yet).

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
mkdir -p models
curl -L -o models/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
curl -L -o models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

## Run

```sh
.venv/bin/python glance.py
```

Press Q or Esc in the video window to quit.

## Status

Work in progress, built in stages. Currently: stage 2 (webcam view with landmarks; prints "click" once per pinch).
