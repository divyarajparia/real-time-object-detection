from ultralytics import YOLO
import cv2
import cvzone
import math
from sort import *

# cap = cv2.VideoCapture(0)  # Use this for webcam on local laptop
cap = cv2.VideoCapture("../Videos/cars.mp4")  # Use this for video file

cap.set(3, 1280) #width
cap.set(4, 720) #height

# Get video properties for output
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Setup video writer to save output
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('car_counter.mp4', fourcc, fps, (width, height))

print(f"Processing video: {width}x{height} @ {fps}fps")
print("Output will be saved to: output_detection.mp4")

model = YOLO('../yolo-weights/yolov8l.pt')

classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
              "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
              "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
              "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
              "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
              "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
              "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
              "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
              "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush"
              ]
 

mask = cv2.imread("region-mask.png")

#tracking
tracker = Sort(max_age=20, min_hits = 3, iou_threshold=0.3)

limits = [400, 297, 673, 297]

totalCount = 0

frame_count = 0
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
ids = set()
while True:
    success, img = cap.read()

    # Check if frame was read successfully
    if not success:
        print(f"\nFinished! Processed {frame_count} frames")
        break

    # Apply mask to the frame
    imgRegion = cv2.bitwise_and(img, mask)

    results = model(imgRegion, stream=True)

    detections = np.empty((0, 5))
    det_classes = []

    for r in results:
        boxes = r.boxes
        for box in boxes:
            #bounding box
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            w, h = x2 - x1, y2 - y1
            bbox = x1, y1, w, h

            #confidence
            conf = math.ceil((box.conf[0]*100))/100

            #class name
            cls = int(box.cls[0])
            currentClass = classNames[cls]

            if (currentClass == 'car' or currentClass == 'truck' or currentClass == 'bus' or currentClass == 'motorbike') and conf > 0.3:
                # cvzone.cornerRect(img, bbox, l = 8, rt = 5)
                # cvzone.putTextRect(img, f'{classNames[cls]} {conf}', (max(0, x1), max(35, y1)), scale = 0.6, thickness = 1, offset=3)
                currentArray = np.array([x1, y1, x2, y2, conf])
                detections = np.vstack((detections, currentArray))
                det_classes.append(currentClass)
    
    resultsTracker = tracker.update(detections)
    cv2.line(img, (limits[0], limits[1]), (limits[2], limits[3]), (0, 0, 255), thickness = 5)
    for result in resultsTracker:
        x1, y1, x2, y2, id = result
    
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        w, h = x2 - x1, y2 - y1
        print(result)
        cvzone.cornerRect(img, (x1, y1, w, h), l = 8, rt = 2, colorR = (255, 0, 255))

        # Match tracked box to closest detection to recover class name
        cx, cy = x1 + w // 2, y1 + h // 2
        label = "vehicle"
        min_dist = float('inf')
        for i in range(len(detections)):
            dx = (detections[i][0] + detections[i][2]) / 2
            dy = (detections[i][1] + detections[i][3]) / 2
            dist = (cx - dx) ** 2 + (cy - dy) ** 2
            if dist < min_dist:
                min_dist = dist
                label = det_classes[i]
        cvzone.putTextRect(img, label, (max(0, x1), max(35, y1)), scale = 2, thickness = 3, offset=10)
        cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)

        if limits[0] < cx < limits[2] and limits[1] - 20 < cy < limits[3] + 20:
            if id not in ids:
                ids.add(id)
                totalCount += 1
                cv2.line(img, (limits[0], limits[1]), (limits[2], limits[3]), (0, 255, 0), thickness = 5)
    
    
    cvzone.putTextRect(img, f'Count: {totalCount}', (50, 50))
        


    # Write frame to output video
    out.write(img)

    frame_count += 1
    # Show progress every 30 frames
    if frame_count % 30 == 0:
        progress = int(frame_count / total_frames * 100) if total_frames > 0 else 0
        print(f"Progress: {frame_count}/{total_frames} frames ({progress}%)")
