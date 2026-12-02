#!/usr/bin/env python3
"""Person tracking with persistent IDs and periodic face crops.

Uses Ultralytics YOLO for detection + ByteTrack for multi-object tracking,
and MediaPipe Tasks Face Detector to crop actual faces (not full-body boxes).
"""

from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from ultralytics import YOLO

FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
FACE_MODEL_NAME = "blaze_face_short_range.tflite"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect and track people with unique IDs; save face crops on an interval.",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Video path, image, RTSP URL, or webcam index (default: 0).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="Ultralytics YOLO weights (default: yolo11n.pt).",
    )
    parser.add_argument(
        "--tracker",
        type=str,
        default="bytetrack.yaml",
        choices=["bytetrack.yaml", "botsort.yaml"],
        help="Built-in Ultralytics tracker config.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.4,
        help="Person detection confidence threshold.",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.5,
        help="NMS IoU threshold.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="",
        help="Inference device, e.g. cpu, 0, mps. Empty = auto.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("saved_faces"),
        help="Directory for face crops.",
    )
    parser.add_argument(
        "--save-video",
        type=Path,
        default=None,
        help="Optional path for annotated output video (e.g. output.mp4).",
    )
    parser.add_argument(
        "--save-interval",
        type=float,
        default=10.0,
        help="Seconds between face crop saves per track.",
    )
    parser.add_argument(
        "--face-conf",
        type=float,
        default=0.5,
        help="MediaPipe face detection confidence.",
    )
    parser.add_argument(
        "--face-model",
        type=Path,
        default=Path("models") / FACE_MODEL_NAME,
        help="Path to BlazeFace .tflite (downloaded automatically if missing).",
    )
    parser.add_argument(
        "--show",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show live preview window (use --no-show for headless).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after N frames (0 = entire source).",
    )
    return parser.parse_args()


def resolve_source(source: str):
    """Return an OpenCV-compatible source (int webcam index or path/URL string)."""
    if source.isdigit():
        return int(source)
    path = Path(source)
    if path.exists():
        return str(path.resolve())
    return source


def ensure_face_model(model_path: Path) -> Path:
    if model_path.exists():
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading face model -> {model_path}")
    urllib.request.urlretrieve(FACE_MODEL_URL, model_path)
    return model_path


def create_face_detector(model_path: Path, min_conf: float) -> mp_vision.FaceDetector:
    options = mp_vision.FaceDetectorOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp_vision.RunningMode.IMAGE,
        min_detection_confidence=min_conf,
    )
    return mp_vision.FaceDetector.create_from_options(options)


def clip_box(x1: int, y1: int, x2: int, y2: int, width: int, height: int):
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width))
    y2 = max(0, min(y2, height))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def detect_face_in_person(
    frame: np.ndarray,
    person_box: tuple[int, int, int, int],
    face_detector: mp_vision.FaceDetector,
) -> tuple[int, int, int, int] | None:
    """Return a face box in full-frame coords, or a head-region fallback."""
    x1, y1, x2, y2 = person_box
    person_roi = frame[y1:y2, x1:x2]
    if person_roi.size == 0:
        return None

    rgb = cv2.cvtColor(person_roi, cv2.COLOR_BGR2RGB)
    # MediaPipe Image expects contiguous RGB uint8.
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    result = face_detector.detect(mp_image)

    if not result.detections:
        head_h = max(1, (y2 - y1) // 3)
        return x1, y1, x2, y1 + head_h

    det = max(result.detections, key=lambda d: d.categories[0].score if d.categories else 0.0)
    bbox = det.bounding_box  # absolute pixels in the ROI image
    fx1 = x1 + int(bbox.origin_x)
    fy1 = y1 + int(bbox.origin_y)
    fx2 = fx1 + int(bbox.width)
    fy2 = fy1 + int(bbox.height)

    pad_x = int(0.1 * max(1, fx2 - fx1))
    pad_y = int(0.15 * max(1, fy2 - fy1))
    return clip_box(
        fx1 - pad_x,
        fy1 - pad_y,
        fx2 + pad_x,
        fy2 + pad_y,
        frame.shape[1],
        frame.shape[0],
    )


def save_face_crop(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    track_id: int,
    output_dir: Path,
) -> Path | None:
    x1, y1, x2, y2 = box
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")[:-3]
    out_path = output_dir / f"face_id{track_id}_{stamp}.jpg"
    if cv2.imwrite(str(out_path), crop):
        return out_path
    return None


def draw_overlay(
    frame: np.ndarray,
    person_box: tuple[int, int, int, int],
    face_box: tuple[int, int, int, int] | None,
    track_id: int,
    conf: float | None,
) -> None:
    x1, y1, x2, y2 = person_box
    cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 200, 80), 2)
    label = f"ID {track_id}"
    if conf is not None:
        label += f"  {conf:.2f}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), (40, 200, 80), -1)
    cv2.putText(
        frame,
        label,
        (x1 + 3, y1 - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )
    if face_box is not None:
        fx1, fy1, fx2, fy2 = face_box
        cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), (0, 165, 255), 2)


def main() -> int:
    args = parse_args()
    source = resolve_source(args.source)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ensure_face_model(args.face_model)
    face_detector = create_face_detector(args.face_model, args.face_conf)

    model = YOLO(args.model)
    device = args.device or None

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: could not open source: {args.source}", file=sys.stderr)
        face_detector.close()
        return 1

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    writer = None
    if args.save_video is not None:
        args.save_video.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(args.save_video), fourcc, fps, (width, height))

    last_save_by_id: dict[int, float] = {}
    frame_idx = 0
    unique_ids: set[int] = set()
    faces_saved = 0
    started = time.perf_counter()

    print(
        f"Tracking people with {args.model} + {args.tracker} "
        f"(conf={args.conf}). Press q to quit."
    )

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_idx += 1
            if args.max_frames and frame_idx > args.max_frames:
                break

            results = model.track(
                frame,
                persist=True,
                tracker=args.tracker,
                conf=args.conf,
                iou=args.iou,
                classes=[0],  # person
                device=device,
                verbose=False,
            )
            result = results[0]
            annotated = frame.copy()
            now = time.monotonic()

            boxes = result.boxes
            if boxes is not None and boxes.id is not None:
                xyxy = boxes.xyxy.cpu().numpy()
                ids = boxes.id.cpu().numpy().astype(int)
                confs = (
                    boxes.conf.cpu().numpy()
                    if boxes.conf is not None
                    else [None] * len(ids)
                )

                for box, track_id, conf in zip(xyxy, ids, confs):
                    unique_ids.add(int(track_id))
                    person_box = clip_box(
                        int(box[0]),
                        int(box[1]),
                        int(box[2]),
                        int(box[3]),
                        annotated.shape[1],
                        annotated.shape[0],
                    )
                    if person_box is None:
                        continue

                    face_box = detect_face_in_person(annotated, person_box, face_detector)
                    draw_overlay(
                        annotated,
                        person_box,
                        face_box,
                        int(track_id),
                        float(conf) if conf is not None else None,
                    )

                    last = last_save_by_id.get(int(track_id), 0.0)
                    if now - last >= args.save_interval:
                        crop_box = face_box or person_box
                        saved = save_face_crop(
                            annotated,
                            crop_box,
                            int(track_id),
                            args.output_dir,
                        )
                        if saved is not None:
                            last_save_by_id[int(track_id)] = now
                            faces_saved += 1
                            print(f"[frame {frame_idx}] saved {saved.name}")

            if writer is not None:
                if annotated.shape[1] != width or annotated.shape[0] != height:
                    annotated = cv2.resize(annotated, (width, height))
                writer.write(annotated)

            if args.show:
                cv2.imshow("YOLO + ByteTrack | Face ID", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        face_detector.close()
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - started
    print(
        f"Done. frames={frame_idx} unique_ids={len(unique_ids)} "
        f"faces_saved={faces_saved} elapsed={elapsed:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
