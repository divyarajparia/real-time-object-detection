from ultralytics import YOLO

# Load pretrained YOLOv8 large model (COCO weights as starting point)
model = YOLO('yolov8l.pt')

# Train on Construction-PPE dataset (auto-downloads from Ultralytics)
# Dataset classes (11):
#   0: helmet,  1: gloves,    2: vest,      3: boots,     4: goggles,
#   5: none,    6: Person,    7: no_helmet,  8: no_goggle, 9: no_gloves,
#  10: no_boots
results = model.train(data='construction-ppe.yaml', epochs=50, imgsz=640)
