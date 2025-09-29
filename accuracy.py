from ultralytics import YOLO

# Load your trained model
model = YOLO(r"C:\Users\chakr\OneDrive\Desktop\python_workspace\runs\detect\plastic_detection2\weights\best.pt")

# Evaluate on validation set
metrics = model.val()  # this uses data.yaml's val split

print("\n🔹 Model Evaluation Metrics 🔹")
print(f"Precision     : {metrics.box.map:.4f}")      # mAP50-95 (general measure)
print(f"Recall        : {metrics.box.map50:.4f}")    # mAP50
print(f"mAP@50        : {metrics.box.map50:.4f}")
print(f"mAP@50-95     : {metrics.box.map:.4f}")
print(f"Per-class AP  : {metrics.box.maps}")         # per-class mAP values
