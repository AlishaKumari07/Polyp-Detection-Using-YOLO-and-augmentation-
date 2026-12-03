import random
import shutil
from pathlib import Path

# Folders
dataset_folder = Path(__file__).resolve().parent
images_folder = dataset_folder / "images"
labels_folder = dataset_folder / "yolo_labels"

# Output folders
base_folder = dataset_folder / "yolo_dataset"

train_images = base_folder / "images" / "train"
val_images = base_folder / "images" / "val"
train_labels = base_folder / "labels" / "train"
val_labels = base_folder / "labels" / "val"

# Get all images
images = [
    path.name for path in images_folder.iterdir()
    if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
]
images.sort()
missing_labels = [
    f"{Path(image).stem}.txt"
    for image in images
    if not (labels_folder / f"{Path(image).stem}.txt").is_file()
]
if missing_labels:
    raise FileNotFoundError(
        f"{len(missing_labels)} image annotations are missing; first missing label: "
        f"{labels_folder / missing_labels[0]}"
    )

# Shuffle images
random.Random(42).shuffle(images)

# 80% training, 20% validation
split = int(0.8 * len(images))

train = images[:split]
val = images[split:]

expected_files = {
    train_images: set(train),
    val_images: set(val),
    train_labels: {f"{Path(image).stem}.txt" for image in train},
    val_labels: {f"{Path(image).stem}.txt" for image in val},
}
for folder, expected in expected_files.items():
    if folder.exists():
        unexpected = {path.name for path in folder.iterdir()} - expected
        if unexpected:
            raise FileExistsError(
                f"Unexpected existing files in {folder}; move or remove them "
                "before rebuilding to avoid mixing dataset splits."
            )

# Create folders only after validating existing contents.
for folder in expected_files:
    folder.mkdir(parents=True, exist_ok=True)

# Copy training files
for image in train:
    shutil.copy(images_folder / image, train_images / image)

    label = f"{Path(image).stem}.txt"
    shutil.copy(labels_folder / label, train_labels / label)

# Copy validation files
for image in val:
    shutil.copy(images_folder / image, val_images / image)

    label = f"{Path(image).stem}.txt"
    shutil.copy(labels_folder / label, val_labels / label)

print("Dataset preparation completed!")
print("Training images:", len(train))
print("Validation images:", len(val))