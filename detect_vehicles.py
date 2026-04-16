import argparse
import importlib.util
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import DefaultDict

import cv2
from ultralytics import YOLO

DEFAULT_VEHICLE_CLASSES = [
    "car",
    "truck",
    "bus",
    "motorcycle",
    "motorbike",
    "bicycle",
    "auto rickshaw",
    "auto_rickshaw",
    "rickshaw",
    "three wheelers -cng-",
    "scooter",
    "pickup",
    "van",
    "suv",
    "taxi",
    "minivan",
    "minibus",
]
CLASS_ALIASES = {
    "motorcycle": ["motorbike", "bike"],
    "motorbike": ["motorcycle", "bike"],
    "auto rickshaw": ["auto_rickshaw", "rickshaw", "three wheelers -cng-"],
    "auto_rickshaw": ["auto rickshaw", "rickshaw", "three wheelers -cng-"],
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v", ".webm"}
STREAM_PREFIXES = ("rtsp://", "rtmp://", "http://", "https://")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vehicle detection for images, videos, webcam, and network streams."
    )
    parser.add_argument("--source", required=True, help="Image/video path, camera index, or stream URL.")
    parser.add_argument("--weights", default="yolov8m.pt", help="Model path, e.g. yolov8m.pt or best.pt.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.60, help="NMS IoU threshold.")
    parser.add_argument("--imgsz", type=int, default=960, help="Inference image size.")
    parser.add_argument("--max-det", type=int, default=300, help="Max detections per frame.")
    parser.add_argument("--device", default="cpu", help='Inference device, e.g. "cpu", "0", "0,1".')
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help='Class names or IDs to detect, e.g. --classes car truck or --classes 2 5 7.',
    )
    parser.add_argument(
        "--all-classes",
        action="store_true",
        help="Disable vehicle-only filtering and detect all classes.",
    )
    parser.add_argument("--track", action="store_true", help="Enable BYTETrack for video/webcam.")
    parser.add_argument("--tracker", default="bytetrack.yaml", help="Tracker config when --track is used.")
    parser.add_argument(
        "--enhance-low-light",
        action="store_true",
        help="Apply CLAHE contrast enhancement before detection.",
    )
    parser.add_argument(
        "--tta",
        action="store_true",
        help="Enable test-time augmentation (slower, often better recall).",
    )
    parser.add_argument("--agnostic-nms", action="store_true", help="Use class-agnostic NMS.")
    parser.add_argument("--half", action="store_true", help="Use FP16 inference when supported.")
    parser.add_argument("--hide-labels", action="store_true", help="Hide class labels in output.")
    parser.add_argument("--hide-conf", action="store_true", help="Hide confidence in output.")
    parser.add_argument("--line-width", type=int, default=2, help="Bounding box line width.")
    parser.add_argument("--show", action="store_true", help="Show live output window.")
    parser.add_argument("--no-save", action="store_true", help="Do not save annotated output.")
    parser.add_argument("--output", default=None, help="Custom output file path.")
    parser.add_argument("--fps", type=float, default=30.0, help="Fallback FPS if source FPS is unavailable.")
    parser.add_argument("--max-frames", type=int, default=0, help="Process at most N frames (0 = all).")
    return parser.parse_args()


def is_camera_source(source: str) -> bool:
    return source.isdigit()


def is_stream_url(source: str) -> bool:
    source_lower = source.lower()
    return source_lower.startswith(STREAM_PREFIXES)


def is_image_file(source: str) -> bool:
    return Path(source).suffix.lower() in IMAGE_SUFFIXES


def is_video_file(source: str) -> bool:
    return Path(source).suffix.lower() in VIDEO_SUFFIXES


def parse_source(source: str):
    return int(source) if is_camera_source(source) else source


def resolve_class_name(names, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, class_id))
    if isinstance(names, list) and 0 <= class_id < len(names):
        return str(names[class_id])
    return str(class_id)


def resolve_class_ids(model: YOLO, user_classes, vehicle_only: bool):
    names = model.names
    if isinstance(names, list):
        id_to_name = {idx: name for idx, name in enumerate(names)}
    else:
        id_to_name = {int(k): str(v) for k, v in names.items()}

    if user_classes is None and not vehicle_only:
        print("[INFO] Detecting all model classes.")
        return None

    using_default_vehicle_classes = user_classes is None and vehicle_only
    requested = user_classes or DEFAULT_VEHICLE_CLASSES
    name_to_id = {name.lower(): idx for idx, name in id_to_name.items()}

    class_ids = []
    unknown = []
    for token in requested:
        token_clean = token.strip().lower()
        if not token_clean:
            continue
        if token_clean.isdigit():
            class_id = int(token_clean)
            if class_id in id_to_name:
                class_ids.append(class_id)
            else:
                unknown.append(token)
            continue
        if token_clean in name_to_id:
            class_ids.append(name_to_id[token_clean])
        else:
            alias_hits = CLASS_ALIASES.get(token_clean, [])
            matched = False
            for alias in alias_hits:
                alias_key = alias.lower()
                if alias_key in name_to_id:
                    class_ids.append(name_to_id[alias_key])
                    matched = True
            if not matched:
                unknown.append(token)

    class_ids = sorted(set(class_ids))
    if unknown:
        print(f"[WARN] Ignored unknown classes: {', '.join(unknown)}")

    if not class_ids:
        if using_default_vehicle_classes:
            print(
                "[WARN] Default COCO vehicle classes were not found in this model. "
                "Falling back to all classes."
            )
            return None
        raise ValueError("No valid classes were selected. Check --classes or use --all-classes.")

    resolved = ", ".join(resolve_class_name(names, idx) for idx in class_ids)
    print(f"[INFO] Detecting classes: {resolved}")
    return class_ids


def ensure_output_path(source: str, output: str | None, is_video: bool) -> Path:
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    if is_video:
        stem = "webcam" if is_camera_source(source) else Path(source).stem or "stream"
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return out_dir / f"{stem}_det_{stamp}.mp4"

    stem = Path(source).stem or "image"
    return out_dir / f"{stem}_det.jpg"


def enhance_low_light(frame):
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    y_channel, cr_channel, cb_channel = cv2.split(ycrcb)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    y_eq = clahe.apply(y_channel)
    return cv2.cvtColor(cv2.merge((y_eq, cr_channel, cb_channel)), cv2.COLOR_YCrCb2BGR)


def run_inference(model: YOLO, frame, args: argparse.Namespace, class_ids):
    common_kwargs = dict(
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        max_det=args.max_det,
        device=args.device,
        classes=class_ids,
        agnostic_nms=args.agnostic_nms,
        half=args.half,
        augment=args.tta,
        verbose=False,
    )
    if args.track and not getattr(args, "_tracker_checked", False):
        args._tracker_checked = True
        if importlib.util.find_spec("lap") is None:
            print("[WARN] Tracking dependency `lap` is missing. Falling back to detection-only mode.")
            args.track = False

    if args.track:
        try:
            return model.track(frame, tracker=args.tracker, persist=True, **common_kwargs)[0]
        except Exception as exc:
            # Some environments (notably newer Python builds) may miss tracker deps like `lap`.
            print(f"[WARN] Tracking disabled due to runtime error: {exc}")
            args.track = False
    return model.predict(frame, **common_kwargs)[0]


def update_stats(result, names, frame_counts: Counter, unique_tracks: DefaultDict[str, set]):
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return

    class_ids = boxes.cls.int().tolist() if boxes.cls is not None else []
    track_ids = boxes.id.int().tolist() if boxes.id is not None else None

    for idx, class_id in enumerate(class_ids):
        class_name = resolve_class_name(names, int(class_id))
        frame_counts[class_name] += 1
        if track_ids is not None:
            unique_tracks[class_name].add(int(track_ids[idx]))


def render_result(result, args: argparse.Namespace):
    return result.plot(
        labels=not args.hide_labels,
        conf=not args.hide_conf,
        line_width=max(1, args.line_width),
    )


def safe_show(frame, delay: int = 1) -> bool:
    try:
        cv2.imshow("Vehicle Detection", frame)
        key = cv2.waitKey(delay) & 0xFF
        return key in (ord("q"), 27)
    except cv2.error:
        return False


def print_summary(frame_counts: Counter, unique_tracks: DefaultDict[str, set], total_frames: int):
    print(f"\n[INFO] Processed frames: {total_frames}")
    if not frame_counts:
        print("[INFO] No detections found with current thresholds.")
        return

    print("[INFO] Detections per class (all frames):")
    for class_name, count in frame_counts.most_common():
        print(f"  - {class_name}: {count}")

    tracked_any = any(len(ids) > 0 for ids in unique_tracks.values())
    if tracked_any:
        print("[INFO] Unique tracked objects per class:")
        sorted_tracks = sorted(unique_tracks.items(), key=lambda item: len(item[1]), reverse=True)
        for class_name, track_ids in sorted_tracks:
            if track_ids:
                print(f"  - {class_name}: {len(track_ids)}")


def process_image(model: YOLO, args: argparse.Namespace, class_ids):
    frame = cv2.imread(args.source)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {args.source}")

    if args.enhance_low_light:
        frame = enhance_low_light(frame)

    result = run_inference(model, frame, args, class_ids)
    annotated = render_result(result, args)

    frame_counts = Counter()
    unique_tracks: DefaultDict[str, set] = defaultdict(set)
    update_stats(result, model.names, frame_counts, unique_tracks)
    print_summary(frame_counts, unique_tracks, total_frames=1)

    if not args.no_save:
        output_path = ensure_output_path(args.source, args.output, is_video=False)
        cv2.imwrite(str(output_path), annotated)
        print(f"[INFO] Saved output: {output_path}")

    if args.show:
        safe_show(annotated, delay=0)
        cv2.destroyAllWindows()


def process_stream(model: YOLO, args: argparse.Namespace, class_ids):
    cap = cv2.VideoCapture(parse_source(args.source))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1 or fps > 300:
        fps = args.fps

    writer = None
    output_path = ensure_output_path(args.source, args.output, is_video=True) if not args.no_save else None
    frame_counts = Counter()
    unique_tracks: DefaultDict[str, set] = defaultdict(set)
    total_frames = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        total_frames += 1
        if args.max_frames > 0 and total_frames > args.max_frames:
            break

        if args.enhance_low_light:
            frame = enhance_low_light(frame)

        result = run_inference(model, frame, args, class_ids)
        update_stats(result, model.names, frame_counts, unique_tracks)
        annotated = render_result(result, args)

        if writer is None and output_path is not None:
            height, width = annotated.shape[:2]
            writer = cv2.VideoWriter(
                str(output_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                float(fps),
                (width, height),
            )

        if writer is not None:
            writer.write(annotated)

        if args.show and safe_show(annotated):
            break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    print_summary(frame_counts, unique_tracks, total_frames=total_frames)
    if output_path is not None:
        print(f"[INFO] Saved output: {output_path}")


def main():
    args = parse_args()

    if not Path(args.weights).exists():
        print(f"[WARN] Weights not found locally: {args.weights}")
        print("[WARN] Ultralytics will try to download weights if internet is available.")

    model = YOLO(args.weights)
    vehicle_only = not args.all_classes
    class_ids = resolve_class_ids(model, args.classes, vehicle_only=vehicle_only)

    if is_camera_source(args.source) or is_stream_url(args.source):
        process_stream(model, args, class_ids)
        return

    if is_image_file(args.source):
        process_image(model, args, class_ids)
        return

    if is_video_file(args.source):
        process_stream(model, args, class_ids)
        return

    # Unknown extension fallback: try stream logic (works for many URLs and containers).
    process_stream(model, args, class_ids)


if __name__ == "__main__":
    main()
