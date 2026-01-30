# People Counter

Counts people moving in two directions across separate counting lines. Tracks individuals across frames so each person is counted once, and displays running up/down totals on the video.

## What It Does

- Detects people using YOLOv8 Large (COCO pretrained)
- Tracks each person across frames with the SORT algorithm
- Counts people crossing an "up" line and a "down" line separately
- Displays `Count Up` and `Count Down` totals on the top right of the frame
- Writes the annotated output to `people-counter.mp4`

## How to Run

```bash
cd project-2-people-counter
python people-counter.py
```

### What It Expects

- Model weights at `../yolo-weights/yolov8l.pt`
- Input video at `../Videos/people.mp4`
- A region mask image `region-mask.png` in the same directory

## How It Works

Same pipeline as the car counter but filtered to the `person` class only. Two counting lines are defined at different positions in the frame. When a tracked person's center point crosses either line, they're added to the corresponding count.

A shared set of IDs prevents the same person from being counted on both lines.

### Key Parameters

| Parameter | Value | Purpose |
|-----------|-------|---------|
| Confidence threshold | 0.3 | Minimum detection confidence |
| `max_age` | 20 | Frames to keep a track alive without detections |
| `min_hits` | 3 | Detections required to confirm a track |
| `iou_threshold` | 0.3 | Minimum IoU for detection-to-track matching |
| Up line | `[103, 161, 296, 161]` | Pixel coordinates |
| Down line | `[527, 489, 735, 489]` | Pixel coordinates |

## Files

- `people-counter.py` — Main script
- `sort.py` — SORT tracker implementation
- `region-mask.png` — Binary mask defining the detection region
