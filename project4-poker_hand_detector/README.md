# Poker Hand Detector

Fine-tunes YOLOv8 to detect and classify individual playing cards in images. The model learns to recognize 48 card types from a labeled dataset of card images.

## What It Does

- Fine-tunes YOLOv8 Large on a playing card dataset from Roboflow
- Trains for 50 epochs at 640x640 resolution
- Learns to identify 48 distinct playing card classes

## How to Run

### Training

The dataset needs to be downloaded from Roboflow first (or extracted from the zip archive if present). Then:

```bash
cd project4-poker_hand_detector
python fine-tuning.py
```

This fine-tunes from COCO-pretrained YOLOv8L weights. The trained model will be saved to `runs/detect/train/weights/best.pt`.

### Inference

`poker-hand-detector.py` contains a utility function for evaluating poker hands from detected cards. This is a work in progress.

## Dataset

- **Source:** [Roboflow — Playing Cards v2](https://universe.roboflow.com/playing-cards-image-dataset/playing-cards-pwfqi-o64xw/dataset/2)
- **Training images:** 2,009
- **Validation images:** 9
- **Test images:** 8
- **Classes:** 48 card types (rank + suit combinations)
- **Format:** YOLOv8 (normalized bounding boxes)
- **Preprocessing:** Resized to 640x640 (stretch), auto-oriented, EXIF stripped

## Files

- `fine-tuning.py` — Training script
- `poker-hand-detector.py` — Poker hand evaluation utility (in progress)
- `data.yaml` — Dataset configuration pointing to train/val/test splits
