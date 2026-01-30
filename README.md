# Real-Time Object Detection

A collection of object detection projects built with YOLOv8. Each project tackles a different real-world problem — counting vehicles, counting people, detecting safety equipment, and recognizing playing cards — all using the same underlying detection and tracking pipeline.

## Projects

### 1. Car Counter (`project-1-car-counter/`)
Detects and counts vehicles (cars, trucks, buses, motorbikes) crossing a line in traffic footage. Uses SORT tracking to maintain consistent identities across frames and avoid double-counting.

### 2. People Counter (`project-2-people-counter/`)
Counts people moving in two directions — up and down — across separate counting lines. Useful for monitoring foot traffic in malls, transit stations, or public spaces.

### 3. PPE Detection (`project3-ppe/`)
Detects personal protective equipment on construction workers: helmets, vests, gloves, boots, and goggles. Flags missing equipment in red and worn equipment in green. Includes a training script to fine-tune on the Ultralytics Construction-PPE dataset.

### 4. Poker Hand Detector (`project4-poker_hand_detector/`)
Fine-tunes YOLOv8 to recognize individual playing cards (48 classes). Trained on a Roboflow dataset of annotated card images.

### Starter Examples
- `running-yolo/` — Bare-bones YOLO inference on video with live display.
- `yolo-with-webcam/` — Same idea but writes the annotated output to a file instead of displaying it.

## Setup

```bash
pip install -r requirements.txt
```

You'll also need the YOLO model weights. Place them in `yolo-weights/`:
- `yolov8l.pt` — YOLOv8 Large (used by car counter, people counter, and as a base for fine-tuning)
- `yolov8n.pt` — YOLOv8 Nano (lighter alternative)
- `ppe.pt` — Pre-trained PPE detection weights

These can be downloaded from the [Ultralytics releases](https://github.com/ultralytics/assets/releases).

## Project Structure

```
.
├── project-1-car-counter/      # Vehicle counting with tracking
├── project-2-people-counter/   # Bidirectional people counting
├── project3-ppe/               # Safety equipment detection + training
├── project4-poker_hand_detector/ # Playing card recognition
├── running-yolo/               # Basic YOLO inference example
├── yolo-with-webcam/           # Video file processing example
├── yolo-weights/               # Model weights (not tracked in git)
├── Videos/                     # Input videos (not tracked in git)
├── requirements.txt
└── .gitignore
```

Model weights, videos, training datasets, and training run outputs are excluded from version control via `.gitignore`. See each project's README for details on how to run it and what it expects.

## How It Works

All projects follow the same general pipeline:

1. Load a video file (or webcam feed)
2. Run YOLOv8 inference on each frame
3. Filter detections by class and confidence
4. Optionally track objects across frames with SORT
5. Draw annotations and write the result to an output video

The detection model (YOLOv8) handles identifying what's in each frame. The SORT tracker (used in the car and people counters) maintains object identities across frames using Kalman filtering and the Hungarian algorithm, which is what makes counting possible without double-counting the same object.
