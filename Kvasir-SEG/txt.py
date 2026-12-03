import os
from pathlib import Path

# Paths
dataset_folder = Path(__file__).resolve().parent
image_folder = dataset_folder / "images"
bbox_folder = dataset_folder / "bbox"

# Collect base filenames without extensions
image_files = {os.path.splitext(f)[0] for f in os.listdir(image_folder) if os.path.isfile(os.path.join(image_folder, f))}
bbox_files = {os.path.splitext(f)[0] for f in os.listdir(bbox_folder) if os.path.isfile(os.path.join(bbox_folder, f))}

# Check for mismatches
images_without_bbox = image_files - bbox_files
bbox_without_image = bbox_files - image_files

# Report
if images_without_bbox:
    print("Images without corresponding bbox:")
    for f in sorted(images_without_bbox):
        print(f"  {f}")
else:
    print("All images have corresponding bbox.")

if bbox_without_image:
    print("\nBboxes without corresponding image:")
    for f in sorted(bbox_without_image):
        print(f"  {f}")
else:
    print("All bbox files have corresponding images.")

print("\nCheck completed.")
