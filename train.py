from ultralytics import YOLO

# Load YOLOv8 model (choose yolov8n.pt for speed, yolov8s.pt for better accuracy)
model = YOLO("yolov8n.pt")

# Train on your dataset
results = model.train(
    data=r"C:\Users\chakr\OneDrive\Documents\dataset_split\data.yaml",  # path to your data.yaml
    epochs=50,            # number of passes over the dataset
    imgsz=640,            # image resolution (resize to 640x640)
    batch=16,             # number of images per batch
    name="plastic_detection"  # experiment name (saved in runs/detect/)
)
