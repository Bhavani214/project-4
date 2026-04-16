# Kaggle Steps (Fast Training + Inference)

Use these exact steps in a Kaggle Notebook to train faster on GPU.

## 1) Create Notebook

1. Open Kaggle Notebook.
2. Turn on `GPU` accelerator (`Settings -> Accelerator -> GPU`).
3. Add your dataset (the one containing `train/` and `valid/` folders).
4. Add your project files (this repo/scripts) as a Kaggle dataset, or upload them.

## 2) Install Dependencies

```bash
!pip install -q ultralytics==8.4.14 opencv-python pyyaml
```

## 3) Copy Project Files to Working Directory

Replace `<project-files-dataset>` with your Kaggle dataset name that contains
`train_vehicle_detector.py`, `evaluate_vehicle_detector.py`, `detect_vehicles.py`, etc.

```bash
!cp -r /kaggle/input/<project-files-dataset>/* /kaggle/working/
%cd /kaggle/working
```

## 4) Create Correct `data_traffic.yaml`

Replace `<traffic-dataset>` with your Kaggle dataset name that has `train/` and `valid/`.

```python
import yaml

dataset_root = "/kaggle/input/<traffic-dataset>"
src_yaml = f"{dataset_root}/data_1.yaml"  # if present in your dataset
dst_yaml = "/kaggle/working/data_traffic.yaml"

with open(src_yaml, "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

data["path"] = dataset_root
data["train"] = "train/images"
data["val"] = "valid/images"
data["test"] = "valid/images"

with open(dst_yaml, "w", encoding="utf-8") as f:
    yaml.safe_dump(data, f, sort_keys=False)

print("Wrote:", dst_yaml)
print("Classes:", len(data["names"]))
```

## 5) Train on Kaggle GPU

```bash
!python train_vehicle_detector.py \
  --data /kaggle/working/data_traffic.yaml \
  --weights yolov8n.pt \
  --epochs 80 \
  --imgsz 640 \
  --batch 16 \
  --device 0 \
  --workers 2 \
  --project /kaggle/working/runs/train \
  --name vehicle_detector_kaggle
```

If GPU memory is low, reduce `--batch` to `8`.

## 6) Evaluate

```bash
!python evaluate_vehicle_detector.py \
  --data /kaggle/working/data_traffic.yaml \
  --weights /kaggle/working/runs/train/vehicle_detector_kaggle/weights/best.pt \
  --split val \
  --imgsz 640 \
  --batch 16 \
  --device 0 \
  --plots
```

## 7) Run Video/Image Detection

Replace `<video-file.mp4>` with your test video path.

```bash
!python detect_vehicles.py \
  --source /kaggle/input/<traffic-dataset>/<video-file.mp4> \
  --weights /kaggle/working/runs/train/vehicle_detector_kaggle/weights/best.pt \
  --conf 0.20 \
  --imgsz 960 \
  --all-classes
```

Outputs are saved in `/kaggle/working/outputs/`.

## 8) Download Results

```bash
!zip -r /kaggle/working/vehicle_results.zip /kaggle/working/runs /kaggle/working/outputs
```

Then download `vehicle_results.zip` from Kaggle file browser.
