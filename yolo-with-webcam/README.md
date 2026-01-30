# YOLO with Webcam — File Output

Runs YOLOv8 inference on a video and writes the annotated result to an output file. Unlike the `running-yolo` example, this doesn't require a display — it processes the entire video and saves it to disk.

## What It Does

- Loads YOLOv8 Large and processes a video file frame by frame
- Draws bounding boxes with class names and confidence scores
- Writes the full annotated video to `output_detection.mp4`
- Prints progress to the console every 30 frames

## How to Run

```bash
cd yolo-with-webcam
python yolo-webcam.py
```

Expects:
- Model weights at `../yolo-weights/yolov8l.pt`
- Input video at `../Videos/cars.mp4`

Despite the directory name, the script is currently configured to read from a video file, not a webcam. To switch to a webcam, change the capture line to:
```python
cap = cv2.VideoCapture(0)
```
