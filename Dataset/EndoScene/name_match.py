import os
from pathlib import Path

# Paths
dataset_folder = Path(__file__).resolve().parent
image_folder = dataset_folder / "images"
label_folder = dataset_folder / "labels"

# Collect base names (without extensions)
image_names = {os.path.splitext(f)[0] for f in os.listdir(image_folder) if os.path.isfile(os.path.join(image_folder, f))}
label_names = {os.path.splitext(f)[0] for f in os.listdir(label_folder) if os.path.isfile(os.path.join(label_folder, f))}

# Check for mismatches
images_without_label = image_names - label_names
labels_without_image = label_names - image_names

# Print results
if images_without_label:
    print("Images without corresponding label:")
    for f in sorted(images_without_label):
        print(f"  {f}")
else:
    print("All images have corresponding labels ✅")

if labels_without_image:
    print("\nLabels without corresponding image:")
    for f in sorted(labels_without_image):
        print(f"  {f}")
else:
    print("All labels have corresponding images ✅")

print("\nCheck completed.")
