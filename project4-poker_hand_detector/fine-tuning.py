from ultralytics import YOLO

# Load the pre-trained YOLOv8 large model
model = YOLO('yolov8l.pt')

# Train the model
results = model.train(data='data.yaml', epochs=50, imgsz=640)