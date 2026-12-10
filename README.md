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
still. Glance then shows 7 new dots to measure how accurate it is. Next, a
practice screen compares the raw and smoothed gaze dot. Press Space there
to let your gaze move the real pointer.

## Permissions (macOS)

- **Camera**: asked on first run. Click Allow for Terminal.
- **Accessibility**: needed for the off-switch hotkey and to move the
  pointer. System Settings > Privacy & Security > Accessibility > switch on
  your Terminal app, then quit and reopen Terminal.

## Safety

- **Ctrl+Option+G** turns gaze control on/off from any app.
- **Corner failsafe**: push the pointer into any screen corner with your
  trackpad and Glance stops.
- Glance won't move the pointer at all unless the hotkey has permission to work.
- **Q** or **Esc** in a Glance window quits; **C** recalibrates.
- Pinches are ignored for 1 second after you type, and while control is off.

## Clicking

Pinch your thumb and index finger together to left-click. The pointer
freezes as your fingers start to close, so the click lands where you were
aiming, and unfreezes when you open your hand. Double-click, right-click
and dragging aren't supported yet.

## Status

Work in progress, built in stages. Currently: stage 5 (all stages built: gaze moves the pointer, pinch clicks).

## Files

- `glance.py`: the main program
- `tracking.py`: webcam and MediaPipe face/hand detection
- `pinch.py`: pinch detection
- `gaze.py`: eye measurements and the gaze formula
- `calibration.py`: calibration and accuracy-check screens
- `smoothing.py`: steadies the gaze point
- `control.py`: moves the pointer; on/off hotkey; corner failsafe
