import os
from pathlib import Path
from PIL import Image

dataset_folder = Path(__file__).resolve().parent
images_folder = dataset_folder / "images"
labels_folder = dataset_folder / "labels"
output_folder = dataset_folder / "yolo_labels"

os.makedirs(output_folder, exist_ok=True)

for label_file in os.listdir(labels_folder):

    if not label_file.endswith(".txt"):
        continue

    image_name = os.path.splitext(label_file)[0]

    # Find the image
    image_path = None

    for ext in [".jpg", ".jpeg", ".png"]:
        possible = os.path.join(images_folder, image_name + ext)

        if os.path.exists(possible):
            image_path = possible
            break

    if image_path is None:
        print("Image not found:", image_name)
        continue

    # Get image dimensions
    image = Image.open(image_path)
    img_width, img_height = image.size

    # Read ALL annotation lines
    with open(os.path.join(labels_folder, label_file), "r") as f:
        lines = f.readlines()

    yolo_lines = []

    for line in lines:

        line = line.strip()

        if not line:
            continue

        parts = line.split()

        if len(parts) != 5:
            print("Invalid annotation:", label_file, line)
            continue

        x1 = float(parts[1])
        y1 = float(parts[2])
        x2 = float(parts[3])
        y2 = float(parts[4])

        # Convert to YOLO format
        center_x = ((x1 + x2) / 2) / img_width
        center_y = ((y1 + y2) / 2) / img_height

        width = (x2 - x1) / img_width
        height = (y2 - y1) / img_height

        # 0 = polyp
        yolo_line = f"0 {center_x} {center_y} {width} {height}"

        yolo_lines.append(yolo_line)

    # Save ALL converted annotations
    output_path = os.path.join(output_folder, label_file)

    with open(output_path, "w") as f:
        f.write("\n".join(yolo_lines))

print("Conversion completed!")