import os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import cv2
import random
import shutil

# Dataset folder name prefix
dataset_prefix = "CVC-ClinicDB"

# Paths
dataset_folder = Path(__file__).resolve().parent
mask_folder = dataset_folder / "masks"
image_folder = dataset_folder / "images"
label_folder = dataset_folder / "labels"

# Ensure the labels folder exists
os.makedirs(label_folder, exist_ok=True)

# Minimum area threshold
MIN_AREA_THRESHOLD = 20

# --------- Part 1: Creating YOLO labels ---------
for mask_filename in os.listdir(mask_folder):
    if mask_filename.endswith(('.png', '.jpg')):
        mask_path = os.path.join(mask_folder, mask_filename)

        # Open mask and convert to binary
        mask_image = Image.open(mask_path).convert('L')
        mask_array = np.array(mask_image)
        mask_array = np.where(mask_array > 0, 255, 0).astype(np.uint8)

        # Find contours
        contours, _ = cv2.findContours(mask_array, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            print(f"No object found in {mask_filename}, skipping...")
            continue

        label_data = []
        img_width, img_height = mask_image.size

        for contour in contours:
            area = cv2.contourArea(contour)
            if area >= MIN_AREA_THRESHOLD:
                min_x, min_y, width, height = cv2.boundingRect(contour)
                max_x = min_x + width
                max_y = min_y + height

                center_x = (min_x + max_x) / 2
                center_y = (min_y + max_y) / 2

                # Normalize
                center_x_norm = max(0, min(1, center_x / img_width))
                center_y_norm = max(0, min(1, center_y / img_height))
                width_norm = max(0, min(1, width / img_width))
                height_norm = max(0, min(1, height / img_height))

                label_data.append(f"0 {center_x_norm:.6f} {center_y_norm:.6f} {width_norm:.6f} {height_norm:.6f}")

        if not label_data:
            print(f"No significant objects (area >= {MIN_AREA_THRESHOLD}) found in {mask_filename}, skipping...")
            continue

        # New filename with dataset prefix
        base_name = os.path.splitext(mask_filename)[0]
        new_base_name = (
            base_name
            if base_name.startswith(f"{dataset_prefix}_")
            else f"{dataset_prefix}_{base_name}"
        )

        # Save label
        label_path = os.path.join(label_folder, f"{new_base_name}.txt")
        with open(label_path, 'w') as f:
            f.write("\n".join(label_data))

        print(f"Labels for {mask_filename} saved as {new_base_name}.txt")

        # Rename image if it exists
        image_path = os.path.join(image_folder, mask_filename)
        if os.path.exists(image_path):
            extension = os.path.splitext(mask_filename)[1]
            new_image_path = os.path.join(image_folder, f"{new_base_name}{extension}")
            if image_path != new_image_path and not os.path.exists(new_image_path):
                shutil.move(image_path, new_image_path)

# --------- Part 2: Visualization ---------
# Get all mask filenames
mask_files = [f for f in os.listdir(mask_folder) if f.endswith(('.png', '.jpg'))]

# Select random masks
random_masks = random.sample(mask_files, min(15, len(mask_files)))
images_to_show = []

for mask_filename in random_masks:
    mask_path = os.path.join(mask_folder, mask_filename)
    mask_image = Image.open(mask_path)

    # Corresponding label file
    base_name = os.path.splitext(mask_filename)[0]
    new_base_name = f"{dataset_prefix}_{base_name}"
    label_path = os.path.join(label_folder, f"{new_base_name}.txt")

    if not os.path.exists(label_path):
        continue

    # Read labels
    with open(label_path, 'r') as f:
        label_data = f.readlines()

    draw = ImageDraw.Draw(mask_image)
    img_width, img_height = mask_image.size

    for line in label_data:
        parts = line.strip().split()
        class_id = int(parts[0])
        center_x = float(parts[1])
        center_y = float(parts[2])
        width = float(parts[3])
        height = float(parts[4])

        xmin = int((center_x - width / 2) * img_width)
        ymin = int((center_y - height / 2) * img_height)
        xmax = int((center_x + width / 2) * img_width)
        ymax = int((center_y + height / 2) * img_height)

        # Clip to image boundaries
        xmin = max(0, xmin)
        ymin = max(0, ymin)
        xmax = min(img_width, xmax)
        ymax = min(img_height, ymax)

        draw.rectangle([xmin, ymin, xmax, ymax], outline="red", width=3)

    images_to_show.append(mask_image)

# Show images
for img in images_to_show:
    img.show()

print("All images with significant objects have been displayed. Close the image windows to continue.")
