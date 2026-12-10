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
- **Accessibility** and **Input Monitoring**: needed for the off-switch
  hotkey and to move the pointer. In System Settings > Privacy & Security,
  switch on your Terminal app under both, then quit Terminal (Cmd+Q) and
  reopen it.

## Safety

- **Ctrl+Option+G** turns gaze control on/off from any app.
- **Ctrl+Option+H** turns head fine-tuning on/off from any app.
- **Corner failsafe**: push the pointer into any screen corner with your
  trackpad and Glance stops.
- Glance won't move the pointer at all unless the hotkey has permission to work.
- **Q** or **Esc** in a Glance window quits; **C** recalibrates.
- Gestures are ignored for 1 second after you type, and while control is off.

## Gestures (like Vision Pro)

| Gesture | Does |
|---|---|
| Tap: pinch thumb and index finger, then let go | Click (when you let go) |
| Two quick taps | Double-click (three = triple-click) |
| Pinch, move your hand up or down, let go | Scroll, like dragging the page |

The pointer freezes as your fingers start to close, and stays frozen
briefly after a tap, so clicks and double-clicks land where you were
aiming. You can try the gestures safely on the practice screen, where
nothing is actually clicked. If scrolling feels backwards, set
`SCROLL_DIRECTION = -1` in `gestures.py`. Right-click and dragging aren't
supported yet.

## Head fine-tuning

Webcam gaze tracking is only roughly accurate. Glance measures how rough
after calibration, and if the average error is over 60 points it switches
on head fine-tuning: "eyes jump, head fine-tunes".

1. Look somewhere and the pointer follows your gaze.
2. Rest your eyes for 0.3 s and the pointer locks (eye jitter is ignored).
3. Turn or nod your head slightly to nudge it onto small targets.
4. Look clearly somewhere else and it unlocks and follows again.

## Status

Work in progress, built in stages. Currently: all 5 stages built (gaze moves the pointer, pinch clicks), plus head fine-tuning, double-click and scrolling.

## Files

- `glance.py`: the main program
- `tracking.py`: webcam and MediaPipe face/hand detection
- `pinch.py`: pinch detection
- `gestures.py`: tap, double-tap and pinch-to-scroll
- `gaze.py`: eye measurements and the gaze formula
- `calibration.py`: calibration and accuracy-check screens
- `smoothing.py`: steadies the gaze point
- `aim.py`: combines gaze and head fine-tuning into a pointer position
- `control.py`: moves the pointer; on/off hotkey; corner failsafe

## Tests

Automatic checks with a fake camera, fake windows and a fake mouse (they
never use the webcam or move your real pointer):

```sh
.venv/bin/python -m unittest discover -s tests -t .
```
