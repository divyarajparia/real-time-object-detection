# PPE Detection

Detects personal protective equipment on construction workers in video footage. Identifies both worn and missing safety equipment, color-coding each detection to make violations immediately visible.

## What It Does

- Detects 11 classes of PPE-related objects: helmet, gloves, vest, boots, goggles, and their "missing" counterparts (no_helmet, no_goggle, no_gloves, no_boots), plus Person and a general "none" class
- Color codes detections:
  - **Green** — equipment is being worn (helmet, gloves, vest, boots, goggles)
  - **Red** — equipment is missing (no_helmet, no_goggle, no_gloves, no_boots)
  - **Blue** — neutral objects (Person, none)
- Displays class name and confidence score on each detection
- Writes annotated output to `output_detection.mp4`

## How to Run

### Inference (using existing weights)

```bash
cd project3-ppe
python ppe.py
```

This expects:
- Model weights at `../yolo-weights/ppe.pt`
- Input video at `../Videos/ppe1.mp4`

### Training (to retrain with goggles support)

The included `train_ppe.py` script fine-tunes YOLOv8 Large on the Ultralytics Construction-PPE dataset, which includes goggles and other equipment classes. The dataset is downloaded automatically when you run training.

```bash
cd project3-ppe
python train_ppe.py
```

This will:
1. Download the Construction-PPE dataset (~178 MB) from Ultralytics
2. Fine-tune YOLOv8L for 50 epochs at 640x640 resolution
3. Save the best weights to `runs/detect/train/weights/best.pt`

After training, update the model path in `ppe.py`:
```python
model = YOLO('runs/detect/train/weights/best.pt')
```

## Dataset

Training uses the [Ultralytics Construction-PPE dataset](https://docs.ultralytics.com/datasets/detect/construction-ppe/):
- 1,132 training / 143 validation / 141 test images
- Sourced from real construction environments
- 11 classes with both "wearing" and "not wearing" annotations

## Files

- `ppe.py` — Inference script for video processing
- `train_ppe.py` — Training script (auto-downloads dataset)
- `data.yaml` — Dataset configuration (for the original Roboflow dataset)
