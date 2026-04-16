#!/usr/bin/env python3
"""
🚗 Vehicle Detection Script
Supports: Images, Videos, Webcam (0), RTSP Streams
Usage: python vehicle_detect.py --source 0 --show
"""

import argparse
import sys
import os
import cv2
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
from ultralytics import YOLO

# ─── Configuration ────────────────────────────────────────────────
DEFAULT_VEHICLE_CLASSES = [
    "car", "truck", "bus", "motorcycle", "motorbike", "bicycle",
    "auto rickshaw", "auto_rickshaw", "rickshaw", "scooter", 
    "pickup", "van", "suv", "taxi", "minivan", "minibus",
]

CLASS_ALIASES = {
    "motorcycle": ["motorbike", "bike"],
    "motorbike": ["motorcycle", "bike"],
    "auto rickshaw": ["auto_rickshaw", "rickshaw"],
}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".wmv", ".m4v", ".webm"}
STREAM_PREFIXES = ("rtsp://", "rtmp://", "http://", "https://")

# ─── Argument Parsing ─────────────────────────────────────────────
def parse_args():
    # Check if running without any arguments -> Show Help
    if len(sys.argv) == 1:
        print("🚗 Vehicle Detection Tool")
        print("Usage: python vehicle_detect.py --source <SOURCE> [OPTIONS]")
        print("\nExamples:")
        print("  python vehicle_detect.py --source 0 --show          # Webcam")
        print("  python vehicle_detect.py --source video.mp4 --show  # Video file")
        print("  python vehicle_detect.py --source image.jpg         # Image")
        print("\nRun 'python vehicle_detect.py -h' for full options.")
        sys.exit(0)

    parser = argparse.ArgumentParser(description="Vehicle Detection with YOLO")
    
    # Required
    parser.add_argument("--source", type=str, required=True, 
                        help="Source: 0 (webcam), path/to/image.jpg, path/to/video.mp4, or rtsp://...")
    
    # Model
    parser.add_argument("--weights", type=str, default="yolov5xu.pt", 
                        help="Model path. Default: yolov8n.pt (auto-downloads if missing)")
    
    # Inference
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold (0.0-1.0)")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference size (pixels)")
    parser.add_argument("--device", default="cpu", help="Device: 'cpu', '0', '0,1'")
    
    # Features
    parser.add_argument("--track", action="store_true", help="Enable object tracking")
    parser.add_argument("--show", action="store_true", help="Show live output window")
    parser.add_argument("--save", action="store_true", help="Save annotated output")
    parser.add_argument("--classes", nargs="+", default=None, help="Filter classes (e.g., car bus)")
    
    return parser.parse_args()

# ─── Helpers ──────────────────────────────────────────────────────
def is_camera(s): return str(s).isdigit()
def is_stream(s): return str(s).lower().startswith(STREAM_PREFIXES)
def is_image(s): return Path(s).suffix.lower() in IMAGE_SUFFIXES
def is_video(s): return Path(s).suffix.lower() in VIDEO_SUFFIXES

def get_output_path(source, is_video=False):
    """Generate output filename"""
    Path("runs/detect").mkdir(parents=True, exist_ok=True)
    name = "webcam" if is_camera(source) else Path(source).stem
    suffix = ".mp4" if is_video else ".jpg"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path(f"runs/detect/{name}_{timestamp}{suffix}")

def enhance_frame(frame):
    """Simple CLAHE enhancement for low light"""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

# ─── Processing Logic ─────────────────────────────────────────────
def process_frame(model, frame, args, class_ids=None):
    """Run inference on a single frame"""
    results = model.predict(
        source=frame,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        classes=class_ids,
        verbose=False,
        tracker="bytetrack.yaml" if args.track else None
    )
    return results[0]

def run():
    args = parse_args()
    
    # 1. Validate Source
    source = str(args.source)
    if not (is_camera(source) or is_stream(source) or Path(source).exists()):
        print(f"❌ Error: Source not found or invalid: '{source}'")
        sys.exit(1)

    # 2. Load Model (Auto-download if missing)
    print(f"⏳ Loading model: {args.weights} ...")
    try:
        model = YOLO(args.weights)
        print("✅ Model loaded successfully.")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        print("💡 Tip: Check your internet connection for auto-download.")
        sys.exit(1)

    # 3. Prepare Class Filtering
    class_ids = None
    if args.classes:
        # Simple mapping: if user types name, try to find index in model.names
        names = model.names
        id_map = {v.lower(): k for k, v in names.items()} if isinstance(names, dict) else {v: i for i, v in enumerate(names)}
        class_ids = [id_map.get(c.lower()) for c in args.classes if c.lower() in id_map]
        if class_ids:
            print(f"🎯 Filtering classes: {args.classes}")
        else:
            print("⚠️ Warning: Specified classes not found in model. Detecting all.")

    # 4. Setup Source
    is_cam = is_camera(source) or is_stream(source)
    cap = cv2.VideoCapture(source) if is_cam else None
    is_video_file = not is_cam and is_video(source)
    
    # Video Writer setup
    writer = None
    if args.save and (is_video_file or is_cam):
        out_path = get_output_path(source, is_video=True)
        # Fallback FPS/Size
        fps = int(cap.get(cv2.CAP_PROP_FPS)) if cap else 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if cap else 640
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if cap else 480
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
        print(f"💾 Saving video to: {out_path}")

    stats = Counter()
    print("▶️  Starting detection... (Press 'q' to quit)")

    try:
        while True:
            # Read Frame
            if cap:
                ret, frame = cap.read()
                if not ret: break
            else:
                frame = cv2.imread(source)  # Single image
                if frame is None:
                    print(f"❌ Could not read image: {source}")
                    break

            # Pre-process
            # frame = enhance_frame(frame)  # Uncomment if needed

            # Inference
            results = process_frame(model, frame, args, class_ids)
            
            # Stats Update
            for box in results.boxes:
                cls_id = int(box.cls[0])
                name = model.names[cls_id]
                stats[name] += 1

            # Render
            annotated = results.plot()

            # Display
            if args.show:
                cv2.imshow("Vehicle Detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            # Save
            if writer:
                writer.write(annotated)
            elif args.save and not is_cam:
                # Save single image result
                out_path = get_output_path(source)
                cv2.imwrite(str(out_path), annotated)
                print(f"💾 Saved: {out_path}")
                break  # Stop after processing one image

            # Break loop if processing a static image file
            if not is_cam and not is_video_file:
                break

    except KeyboardInterrupt:
        print("\n⏹️  Stopped by user.")
    finally:
        # Cleanup
        if cap: cap.release()
        if writer: writer.release()
        cv2.destroyAllWindows()
        
        # Print Summary
        if stats:
            print("\n📊 Detection Summary:")
            for name, count in stats.most_common(5):
                print(f"   {name}: {count}")

if __name__ == "__main__":
    run()