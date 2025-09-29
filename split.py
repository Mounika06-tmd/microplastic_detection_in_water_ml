import os, shutil, random

# Path to your dataset
dataset_path = r"C:\Users\chakr\Downloads\Plastic Detection-Instance Segmentation.v1i.yolov8\train"

# Create new split folders
base_path = r"C:\Users\chakr\OneDrive\Documents\dataset_split"
split_dirs = ['train', 'valid', 'test']
for d in split_dirs:
    os.makedirs(os.path.join(base_path, d, "images"), exist_ok=True)
    os.makedirs(os.path.join(base_path, d, "labels"), exist_ok=True)

# Collect all images
images_path = os.path.join(dataset_path, "images")
labels_path = os.path.join(dataset_path, "labels")

images = os.listdir(images_path)
random.shuffle(images)

# Split ratios
train_split = 0.7
valid_split = 0.15

train_count = int(len(images) * train_split)
valid_count = int(len(images) * valid_split)

train_imgs = images[:train_count]
valid_imgs = images[train_count:train_count+valid_count]
test_imgs  = images[train_count+valid_count:]

def move_files(img_list, subset):
    for img in img_list:
        label = img.replace(".jpg", ".txt").replace(".png", ".txt")
        shutil.copy(os.path.join(images_path, img), os.path.join(base_path, subset, "images", img))
        shutil.copy(os.path.join(labels_path, label), os.path.join(base_path, subset, "labels", label))

move_files(train_imgs, "train")
move_files(valid_imgs, "valid")
move_files(test_imgs, "test")

print("Dataset successfully split!")
