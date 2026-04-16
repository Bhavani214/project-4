# Vehicle Detection (Images + Video)

This project is built to detect vehicles more accurately in both images and video streams.
It includes:

- `detect_vehicles.py`: inference for image, video, webcam, RTSP/HTTP streams.
- `create_data_yaml.py`: helper to build YOLO `data.yaml`.
- `train_vehicle_detector.py`: training script with strong defaults for vehicle datasets.
- `evaluate_vehicle_detector.py`: precision/recall/mAP evaluation.

## 1) Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 2) Run Detection

Image:

```powershell
python detect_vehicles.py --source "Pias--93-_jpg.rf.3e366c369c058a18d6f2f3b7baf614c9.jpg" --weights yolov8m.pt
```

Video:

```powershell
python detect_vehicles.py --source "output.avi" --weights yolov8m.pt --track
```

Useful accuracy options:

```powershell
python detect_vehicles.py --source "your_video.mp4" --weights yolov8m.pt --conf 0.20 --iou 0.60 --imgsz 1280 --track --tta --enhance-low-light
```

Notes:

- Default mode is vehicle-focused (`car`, `truck`, `bus`, `motorcycle`, `bicycle`).
- Use `--all-classes` to disable vehicle filtering.
- Output is saved to `outputs/` unless `--no-save` is used.

## 3) Prepare Dataset YAML

Expected structure:

```text
dataset_root/
  images/
    train/
    val/
    test/
  labels/
    train/
    val/
    test/
```

Create `data.yaml`:

```powershell
python create_data_yaml.py --dataset-root "C:\path\to\traffic_data" --classes car bus truck motorcycle bicycle person
```

## 4) Train a Better Model

```powershell
python train_vehicle_detector.py --data "C:\path\to\traffic_data\data.yaml" --weights yolov8m.pt --epochs 120 --imgsz 960 --batch 8 --device 0
```

If you do not have CUDA, use `--device cpu`.

## 5) Evaluate Accuracy

```powershell
python evaluate_vehicle_detector.py --data "C:\path\to\traffic_data\data.yaml" --weights "runs\train\vehicle_detector\weights\best.pt" --split test --plots
```

## Why Detection Fails and How to Fix It

1. Domain mismatch:
   A general model struggles on your camera angle, weather, or local vehicle types. Fine-tune with your own labeled data.
2. Too high confidence threshold:
   Start around `--conf 0.20` to reduce misses, then raise if false positives are high.
3. Input resolution too low:
   Try `--imgsz 960` or `--imgsz 1280`, especially for far or small vehicles.
4. Night/rain scenes:
   Use `--enhance-low-light` and include similar scenes during training.
5. Wrong class filtering:
   If your custom model uses different class names, pass exact names with `--classes ...` or use `--all-classes`.

## Recommended Next Step for Best Accuracy

1. Label 500-2000 images from your real target camera setup.
2. Train with `train_vehicle_detector.py`.
3. Evaluate with `evaluate_vehicle_detector.py`.
4. Deploy `best.pt` in `detect_vehicles.py`.
