# Facedetection_with_uniqueID

Real-time **person tracking with persistent unique IDs** and **periodic face crops**, built for therapy / session video analysis (e.g. therapist + child).

This release upgrades the original YOLOv5 + SORT prototype to a modern, installable stack:

| Then | Now |
|------|-----|
| YOLOv5 via local `torch.hub` clone | **Ultralytics YOLO11** (`yolo11n.pt` by default) |
| Separate SORT repo + Windows hard-coded paths | Built-in **ByteTrack** / **BoT-SORT** |
| Full-body boxes saved as “faces” | **MediaPipe Tasks BlazeFace** crops (with head-region fallback) |
| Hard-coded `C:\...` paths | Cross-platform **CLI** (`argparse`) |
| Preview only | Optional **annotated MP4 export** + per-ID save cadence |

## Features

- Persistent track IDs across frames (re-entry / brief occlusion handled by the tracker buffer)
- Person-only detection (`classes=[0]`) with tunable confidence / IoU
- Face crop every N seconds **per track ID** (not a global timer)
- Webcam, video file, or stream URL as source
- Live preview (`--show` / `--no-show`) and optional `--save-video`

## Requirements

- Python **3.10+**
- A working OpenCV GUI backend if you want the preview window

## Install

```bash
git clone https://github.com/nj7782/Facedetection_with_uniqueID.git
cd Facedetection_with_uniqueID
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Ultralytics downloads `yolo11n.pt` automatically on first run. The BlazeFace `.tflite` face model is fetched into `models/` the first time you run tracking.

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

Headless / server:

```bash
python detect_and_track.py --source session.mp4 --no-show --save-video outputs/tracked.mp4
```

### Useful flags

| Flag | Default | Meaning |
|------|---------|---------|
| `--source` | `0` | Webcam index, file path, or URL |
| `--model` | `yolo11n.pt` | Any Ultralytics detect weights |
| `--tracker` | `bytetrack.yaml` | `bytetrack.yaml` or `botsort.yaml` |
| `--conf` | `0.4` | Person detection confidence |
| `--save-interval` | `10` | Seconds between crops **per ID** |
| `--face-conf` | `0.5` | MediaPipe face min confidence |
| `--face-model` | `models/blaze_face_short_range.tflite` | BlazeFace model path |
| `--device` | auto | e.g. `cpu`, `0`, `mps` |
| `--max-frames` | `0` | Limit frames (debug) |

Press **q** in the preview window to stop early.

## Output

- **Preview / video:** green person boxes labeled `ID N`, orange face boxes
- **Crops:** `saved_faces/face_id{N}_{UTC_timestamp}.jpg`

Sample crops from an earlier run are in `saved_faces/`. A demo recording is in `Output Screen recording.mp4`.

## Project layout

```text
detect_and_track.py   # CLI entrypoint
requirements.txt
saved_faces/          # example / generated face crops
Output Screen recording.mp4
```

## Notes

- Prefer `botsort.yaml` when the camera moves a lot; keep `bytetrack.yaml` for static cameras and lower overhead.
- Face detection runs inside each person ROI via MediaPipe Tasks. If no face is found, the upper third of the person box is saved instead.
- This tool is for research / assistive analysis. Handle therapy footage and biometric face data under your applicable privacy rules.

## License

Use and modify freely for your own projects unless otherwise noted by upstream model licenses (Ultralytics / YOLO, MediaPipe).
