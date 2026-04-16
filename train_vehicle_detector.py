import argparse
from pathlib import Path
from statistics import fmean

import torch
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a high-accuracy YOLO vehicle detector.")
    parser.add_argument("--data", required=True, help="Path to data.yaml.")
    parser.add_argument("--weights", default="yolov8m.pt", help="Starting weights (pretrained or custom).")
    parser.add_argument("--epochs", type=int, default=120, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=960, help="Image size.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
    parser.add_argument("--device", default="cpu", help='Training device, e.g. "cpu", "0", "0,1".')
    parser.add_argument("--workers", type=int, default=8, help="Dataloader workers.")
    parser.add_argument("--project", default="runs/train", help="Output project directory.")
    parser.add_argument("--name", default="vehicle_detector", help="Run name.")
    parser.add_argument("--patience", type=int, default=40, help="Early stopping patience.")
    parser.add_argument("--optimizer", default="AdamW", help="Optimizer: SGD, Adam, AdamW, etc.")
    parser.add_argument("--lr0", type=float, default=0.001, help="Initial learning rate.")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final learning-rate multiplier.")
    parser.add_argument("--weight-decay", type=float, default=0.0005, help="Weight decay.")
    parser.add_argument("--close-mosaic", type=int, default=10, help="Disable mosaic this many epochs before end.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--cache", choices=["none", "ram", "disk"], default="disk", help="Dataset caching mode.")
    parser.add_argument("--resume", action="store_true", help="Resume last training run.")
    parser.add_argument("--val-split", choices=["val", "test"], default="val", help="Split for post-train validation.")

    # Augmentation controls
    parser.add_argument("--degrees", type=float, default=5.0, help="Random rotation (+/- degrees).")
    parser.add_argument("--translate", type=float, default=0.10, help="Random translation.")
    parser.add_argument("--scale", type=float, default=0.50, help="Random scale.")
    parser.add_argument("--shear", type=float, default=2.0, help="Random shear.")
    parser.add_argument("--perspective", type=float, default=0.0, help="Random perspective.")
    parser.add_argument("--flipud", type=float, default=0.0, help="Vertical flip probability.")
    parser.add_argument("--fliplr", type=float, default=0.5, help="Horizontal flip probability.")
    parser.add_argument("--mosaic", type=float, default=1.0, help="Mosaic probability.")
    parser.add_argument("--mixup", type=float, default=0.10, help="MixUp probability.")
    parser.add_argument("--copy-paste", type=float, default=0.10, help="Copy-paste probability.")
    parser.add_argument("--hsv-h", type=float, default=0.015, help="HSV hue augmentation.")
    parser.add_argument("--hsv-s", type=float, default=0.70, help="HSV saturation augmentation.")
    parser.add_argument("--hsv-v", type=float, default=0.40, help="HSV value augmentation.")
    return parser.parse_args()


def mean_metric(values) -> float:
    if values is None:
        return 0.0
    if hasattr(values, "tolist"):
        values = values.tolist()
    if isinstance(values, (list, tuple)):
        values = [float(v) for v in values]
        return float(fmean(values)) if values else 0.0
    return float(values)


def print_metrics(metrics) -> None:
    box_metrics = getattr(metrics, "box", None)
    if box_metrics is None:
        print("[WARN] Validation metrics not available.")
        return

    precision = mean_metric(getattr(box_metrics, "p", 0.0))
    recall = mean_metric(getattr(box_metrics, "r", 0.0))
    map50 = mean_metric(getattr(box_metrics, "map50", 0.0))
    map5095 = mean_metric(getattr(box_metrics, "map", 0.0))

    print("\n[INFO] Validation summary")
    print(f"  - Precision: {precision:.4f}")
    print(f"  - Recall:    {recall:.4f}")
    print(f"  - mAP@50:    {map50:.4f}")
    print(f"  - mAP@50-95: {map5095:.4f}")


def resolve_training_device(requested_device: str) -> str:
    requested = (requested_device or "cpu").strip().lower()

    if requested == "cpu":
        return "cpu"

    if requested == "mps":
        has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        if has_mps:
            return "mps"
        print("[WARN] MPS requested but unavailable. Falling back to CPU.")
        return "cpu"

    if torch.cuda.is_available():
        return requested_device

    print(
        "[WARN] CUDA device requested but no GPU is available in this PyTorch install. "
        "Falling back to CPU."
    )
    return "cpu"


def main():
    args = parse_args()
    data_path = Path(args.data).expanduser().resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_path}")

    train_device = resolve_training_device(args.device)
    if train_device == "cpu" and args.batch > 4:
        print("[WARN] CPU training works best with smaller batch. Reducing batch from "
              f"{args.batch} to 4.")
        args.batch = 4

    cache_value = None if args.cache == "none" else args.cache

    print("[INFO] Starting training...")
    model = YOLO(args.weights)
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=train_device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        exist_ok=True,
        patience=args.patience,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        weight_decay=args.weight_decay,
        cos_lr=True,
        close_mosaic=args.close_mosaic,
        cache=cache_value,
        seed=args.seed,
        amp=True,
        resume=args.resume,
        degrees=args.degrees,
        translate=args.translate,
        scale=args.scale,
        shear=args.shear,
        perspective=args.perspective,
        flipud=args.flipud,
        fliplr=args.fliplr,
        mosaic=args.mosaic,
        mixup=args.mixup,
        copy_paste=args.copy_paste,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
    )

    run_dir = Path(results.save_dir)
    best_path = run_dir / "weights" / "best.pt"
    last_path = run_dir / "weights" / "last.pt"
    final_weights = best_path if best_path.exists() else (last_path if last_path.exists() else None)

    if final_weights is None:
        print("[WARN] Could not find trained weights in expected path.")
        return

    print(f"[INFO] Training complete. Best weights: {final_weights}")
    print("[INFO] Running post-training validation...")

    val_model = YOLO(str(final_weights))
    metrics = val_model.val(
        data=str(data_path),
        split=args.val_split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=train_device,
        plots=True,
    )
    print_metrics(metrics)


if __name__ == "__main__":
    main()
