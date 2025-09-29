import cv2
from ultralytics import YOLO
from collections import Counter
import os
import matplotlib.pyplot as plt

# Load trained YOLO model
model = YOLO(r"C:\Users\chakr\OneDrive\Desktop\python_workspace\runs\detect\plastic_detection2\weights\best.pt")

# Input image
img_path = r"C:\Users\chakr\Downloads\x-Clean-0384.jpg"

# Output folder
output_dir = r"C:\Users\chakr\OneDrive\Desktop\python_workspace\sample_images"
os.makedirs(output_dir, exist_ok=True)
save_path = os.path.join(output_dir, os.path.basename(img_path))

# Run prediction
results = model.predict(img_path, conf=0.25, save=False, verbose=False)

# Extract detections
boxes = results[0].boxes.xyxy.cpu().numpy()
classes = results[0].boxes.cls.cpu().numpy()
names = model.names

# Classification: Plastic vs Non-Plastic + original type
plastic_classes = {"fiber", "fragment", "pellet"}
non_plastic_classes = {"dirt"}

plastic_count = 0
non_plastic_count = 0
detailed_labels = []

for cls_id in classes:
    cls_name = names[int(cls_id)]
    if cls_name in plastic_classes:
        detailed_labels.append(f"Plastic ({cls_name})")
        plastic_count += 1
    else:
        detailed_labels.append(f"Non-Plastic ({cls_name})")
        non_plastic_count += 1

# Presence, Count, Safe/Unsafe, Purity
presence = len(boxes) > 0
particle_count = len(boxes)
threshold = 5
safe_or_unsafe = "Unsafe" if particle_count > threshold else "Safe"

image = cv2.imread(img_path)
h, w, _ = image.shape
image_area = h * w
particle_area = sum([(x2-x1)*(y2-y1) for x1,y1,x2,y2 in boxes])
purity_index = 1 - (particle_area / image_area)

# Draw bounding boxes
for (box, label) in zip(boxes, detailed_labels):
    x1, y1, x2, y2 = map(int, box)
    color = (0, 255, 0) if "Plastic" in label else (0, 0, 255)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    cv2.putText(image, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

# Save annotated image
cv2.imwrite(save_path, image)

# Print Analysis
print("\n🔹 Analysis Results 🔹")
print("Presence of particles:", presence)
print("Total Particle Count:", particle_count)
print("Plastic Particles:", plastic_count)
print("Non-Plastic Particles:", non_plastic_count)
print("Water Status:", safe_or_unsafe)
print("Purity Index:", round(purity_index, 4))

# Per-class breakdown
class_counts = Counter([names[int(c)] for c in classes])
print("Per-class breakdown:", dict(class_counts))
print(f"✅ Annotated image saved at: {save_path}")

# ---- Single Bar Graph: Count per Particle Type ----
plt.figure(figsize=(8,5))
plt.bar(class_counts.keys(), class_counts.values(), color=['green','blue','orange','red'])
plt.title("Particle Counts by Type")
plt.xlabel("Particle Type")
plt.ylabel("Count")
plt.show()
