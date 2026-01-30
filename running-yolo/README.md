# Running YOLO — Basic Inference

A minimal example of running YOLOv8 inference on a video file. This is a good starting point if you want to see how YOLO detection works before diving into the more involved projects.

## What It Does

- Loads YOLOv8 Large and runs it on each frame of a video
- Draws bounding boxes with class names and confidence scores
- Displays the result in a live OpenCV window
- Loops the video from the beginning when it ends

## How to Run

```bash
cd running-yolo
python yolo_basics.py
```

Expects:
- Model weights at `../yolo-weights/yolov8l.pt`
- Input video at `../Videos/cars.mp4`

Press any key to close the display window.

## Notes

This script uses `cv2.imshow` for live display, which requires a graphical environment. If you're running on a headless server, use the `yolo-with-webcam` example instead — it writes output to a file.
