# Facedetection_with_uniqueID

Real-time **person tracking with persistent unique IDs** and **periodic face crops** for session / therapy-style video analysis.

Built with **Ultralytics YOLO11**, **ByteTrack** (or BoT-SORT), and **MediaPipe Tasks BlazeFace**.

![Tracking preview](docs/screenshots/tracking_preview.png)

## Features

- Persistent track IDs across frames (re-entry / brief occlusion handled by the tracker buffer)
- Person-only detection with tunable confidence / IoU
- Face crop every N seconds **per track ID**
- Webcam, video file, or stream URL as source
- Live preview and optional annotated MP4 export

![IDs and face boxes](docs/screenshots/tracking_ids.png)

## Stack

- **Detection:** Ultralytics YOLO11 (`yolo11n.pt` by default)
- **Tracking:** ByteTrack or BoT-SORT (built into Ultralytics)
- **Faces:** MediaPipe Tasks BlazeFace inside each person ROI (head-region fallback if no face)
- **CLI:** cross-platform `argparse` entrypoint

## Requirements

- Python **3.9+**
- OpenCV GUI backend if you want the preview window

## Install

```bash
git clone https://github.com/nj7782/Facedetection_with_uniqueID.git
cd Facedetection_with_uniqueID
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`yolo11n.pt` downloads on first run. The BlazeFace `.tflite` model is fetched into `models/` automatically.

## Usage

Webcam:

```bash
python detect_and_track.py --source 0
```

Video file + face crops + annotated output:

```bash
python detect_and_track.py \
  --source path/to/session.mp4 \
  --output-dir saved_faces \
  --save-video outputs/tracked.mp4 \
  --save-interval 10 \
  --conf 0.4 \
  --tracker bytetrack.yaml
```

Headless:

```bash
python detect_and_track.py --source session.mp4 --no-show --save-video outputs/tracked.mp4
```

### Flags

| Flag | Default | Meaning |
|------|---------|---------|
| `--source` | `0` | Webcam index, file path, or URL |
| `--model` | `yolo11n.pt` | Ultralytics detect weights |
| `--tracker` | `bytetrack.yaml` | `bytetrack.yaml` or `botsort.yaml` |
| `--conf` | `0.4` | Person detection confidence |
| `--save-interval` | `10` | Seconds between crops **per ID** |
| `--face-conf` | `0.5` | Face min confidence |
| `--face-model` | `models/blaze_face_short_range.tflite` | BlazeFace model path |
| `--device` | auto | e.g. `cpu`, `0`, `mps` |
| `--max-frames` | `0` | Limit frames (debug) |

Press **q** in the preview window to stop early.

## Output

Green person boxes show persistent IDs; orange boxes mark detected faces.

![Tracking overlay](docs/screenshots/tracking_overlay.png)

| Artifact | Location |
|----------|----------|
| Annotated demo clip | [`docs/demo_tracked.mp4`](docs/demo_tracked.mp4) |
| Screenshots | [`docs/screenshots/`](docs/screenshots/) |
| Sample face crops | [`saved_faces/`](saved_faces/) |

Crops are written as `saved_faces/face_id{N}_{UTC_timestamp}.jpg`.

## Project layout

```text
detect_and_track.py
requirements.txt
docs/
  demo_tracked.mp4
  screenshots/
saved_faces/
```

## Notes

- Prefer `botsort.yaml` for moving cameras; `bytetrack.yaml` for static cameras and lower overhead.
- Face detection runs inside each person ROI. If no face is found, the upper third of the person box is saved instead.
- Handle therapy footage and biometric face data under your applicable privacy rules.

## License

Use and modify freely for your own projects unless otherwise noted by upstream model licenses (Ultralytics / YOLO, MediaPipe).
