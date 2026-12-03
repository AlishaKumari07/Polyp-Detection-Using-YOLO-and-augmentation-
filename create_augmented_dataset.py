from pathlib import Path
import cv2
import numpy as np
import shutil
import random

random.seed(42)
np.random.seed(42)

source = Path("Kvasir-SEG/research_split_70_15_15")
destination = Path("Kvasir-SEG/research_augmented_B")

if destination.exists():
    raise FileExistsError("Destination exists. Stopping safely.")

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for split in ["train", "val", "test"]:
    (destination / "images" / split).mkdir(parents=True)
    (destination / "labels" / split).mkdir(parents=True)

# Preserve original validation and test images and labels.
for split in ["val", "test"]:
    for img in (source / "images" / split).iterdir():
        if img.suffix.lower() not in extensions:
            continue
        shutil.copy2(img, destination / "images" / split / img.name)
        label = source / "labels" / split / (img.stem + ".txt")
        shutil.copy2(label, destination / "labels" / split / label.name)

# Copy original training images and labels.
train_images = source / "images" / "train"
train_labels = source / "labels" / "train"

for img in train_images.iterdir():
    if img.suffix.lower() not in extensions:
        continue

    label = train_labels / (img.stem + ".txt")
    if not label.exists():
        raise FileNotFoundError(str(label))

    shutil.copy2(img, destination / "images" / "train" / img.name)
    shutil.copy2(label, destination / "labels" / "train" / label.name)

    image = cv2.imread(str(img))
    if image is None:
        raise ValueError("Cannot read image: " + str(img))

    # Generate four additional versions.
    variants = {}

    # Brightness and contrast
    variants["bright"] = cv2.convertScaleAbs(
        image, alpha=1.2, beta=25
    )

    # Gaussian blur
    variants["blur"] = cv2.GaussianBlur(
        image, (5, 5), 1.2
    )

    # Gaussian noise
    noise = np.random.normal(
        0, 10, image.shape
    ).astype(np.float32)

    noisy = np.clip(
        image.astype(np.float32) + noise, 0, 255
    ).astype(np.uint8)

    variants["noise"] = noisy

    # Reduced contrast
    variants["contrast"] = cv2.convertScaleAbs(
        image, alpha=0.7, beta=20
    )

    for name, augmented in variants.items():
        new_name = img.stem + "_" + name + img.suffix
        output = destination / "images" / "train" / new_name

        if not cv2.imwrite(str(output), augmented):
            raise IOError("Could not save: " + str(output))

        shutil.copy2(
            label,
            destination / "labels" / "train" / (Path(new_name).stem + ".txt")
        )

yaml_text = f"""path: {destination.resolve().as_posix()}
train: images/train
val: images/val
test: images/test

names:
  0: polyp
"""

(destination / "data.yaml").write_text(yaml_text)

print("Experiment B dataset created!")
for split in ["train", "val", "test"]:
    count = len(list((destination / "images" / split).glob("*")))
    print(split, "images:", count)

print("Original training images: 700")
print("Additional augmented images: 2800")
print("Total training images: 3500")
