# Car Counter

Counts vehicles crossing a defined line in a traffic video. Each vehicle is detected, tracked across frames, and counted exactly once as it crosses the counting line.

## What It Does

- Detects cars, trucks, buses, and motorbikes using YOLOv8 Large
- Tracks each vehicle across frames using the SORT algorithm so the same vehicle isn't counted twice
- Labels each detection with its class name (car, truck, bus, motorbike)
- Draws a counting line on the frame — turns green when a vehicle crosses it
- Displays a running total count on screen
- Writes the annotated output to `car_counter.mp4`

## How to Run

```bash
cd project-1-car-counter
python car_counter.py
```

### What It Expects

- Model weights at `../yolo-weights/yolov8l.pt`
- Input video at `../Videos/cars.mp4`
- A region mask image `region-mask.png` in the same directory (used to focus detection on a specific area of the frame)

## How It Works

The script applies a region mask to each frame before running detection, which limits inference to the area of interest and reduces false positives. Detections with confidence above 0.3 are filtered to vehicle classes only, then passed to the SORT tracker.

SORT maintains a Kalman filter for each tracked object and uses IoU-based matching (Hungarian algorithm) to associate new detections with existing tracks. When a tracked vehicle's center point crosses the counting line, it gets counted.

Since the SORT tracker doesn't preserve class information (it only returns bounding boxes and IDs), the script matches each tracked box back to its nearest original detection by center-point distance to recover the class name.

### Key Parameters

| Parameter | Value | Purpose |
|-----------|-------|---------|
| Confidence threshold | 0.3 | Minimum detection confidence |
| `max_age` | 20 | Frames to keep a track alive without new detections |
| `min_hits` | 3 | Detections needed before a track is confirmed |
| `iou_threshold` | 0.3 | Minimum IoU to match a detection to an existing track |
| Counting line | `[400, 297, 673, 297]` | Pixel coordinates of the counting line |

## Files

- `car_counter.py` — Main script
- `sort.py` — SORT tracker implementation (Kalman filter + Hungarian matching)
- `region-mask.png` — Binary mask defining the detection region
