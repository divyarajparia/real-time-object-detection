from ultralytics import YOLO
import cv2
import cvzone
import math

# cap = cv2.VideoCapture(0)  # Use this for webcam on local laptop
cap = cv2.VideoCapture("../Videos/ppe1.mp4")  # Use this for video file

cap.set(3, 1280) #width
cap.set(4, 720) #height

# Get video properties for output
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Setup video writer to save output
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('output_detection.mp4', fourcc, fps, (width, height))

print(f"Processing video: {width}x{height} @ {fps}fps")
print("Output will be saved to: output_detection.mp4")

# Use the new Construction-PPE trained model
# After training, update this path to your best weights, e.g.:
# model = YOLO('runs/detect/train/weights/best.pt')
model = YOLO('../yolo-weights/ppe.pt')

classNames = ['helmet', 'gloves', 'vest', 'boots', 'goggles',
              'none', 'Person', 'no_helmet', 'no_goggle', 'no_gloves', 'no_boots']

 

frame_count = 0
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

mycolor = (0, 0, 255)
while True:
    success, img = cap.read()

    # Check if frame was read successfully
    if not success:
        print(f"\nFinished! Processed {frame_count} frames")
        break

    results = model(img, stream=True)
    for r in results:
        boxes = r.boxes
        for box in boxes:
            #bounding box
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            w, h = x2 - x1, y2 - y1
            bbox = x1, y1, w, h
            # cvzone.cornerRect(img, bbox)
            cv2.rectangle(img, (x1, y1), (x2, y2), mycolor, 3)

            #confidence
            conf = math.ceil((box.conf[0]*100))/100

            #class name
            cls = int(box.cls[0])
            currentClass = classNames[cls]
            if conf > 0.5:

                if currentClass in ("helmet", "gloves", "vest", "boots", "goggles"):
                    mycolor = (0, 255, 0)
                elif currentClass in ("no_helmet", "no_goggle", "no_gloves", "no_boots"):
                    mycolor = (0, 0, 255)
                else:
                    mycolor = (255, 0, 0)

                cvzone.putTextRect(img, f'{classNames[cls]} {conf}', (max(0, x1), max(35, y1)), scale = 1.8, thickness = 1, colorB=mycolor, colorR=mycolor, colorT=(255, 255, 255), offset=5)

    # Write frame to output video
    out.write(img)

    frame_count += 1
    # Show progress every 30 frames
    if frame_count % 30 == 0:
        progress = int(frame_count / total_frames * 100) if total_frames > 0 else 0
        print(f"Progress: {frame_count}/{total_frames} frames ({progress}%)")
