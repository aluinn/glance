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

You'll calibrate first: look at 9 dots, one after another, keeping your head
still. Glance then shows 7 new dots to measure how accurate it is, and
afterwards a dot follows your gaze. Keys: Q or Esc quits, C recalibrates.

The first run asks for camera access for Terminal. Click Allow.

## Status

Work in progress, built in stages. Currently: stage 3 (calibration, accuracy check, on-screen gaze dot; the real mouse isn't moved yet).

## Files

- `glance.py`: the main program
- `tracking.py`: webcam and MediaPipe face/hand detection
- `pinch.py`: pinch detection
- `gaze.py`: eye measurements and the gaze formula
- `calibration.py`: calibration and accuracy-check screens
