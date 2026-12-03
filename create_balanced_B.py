
from pathlib import Path
import cv2
import numpy as np
import random
import shutil
import csv

random.seed(42)
np.random.seed(42)

source = Path("Kvasir-SEG/research_split_70_15_15")
destination = Path("Kvasir-SEG/research_balanced_B")

if destination.exists():
    raise FileExistsError("Destination already exists. Stopping safely.")

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

images = sorted([
    p for p in (source / "images" / "train").iterdir()
    if p.suffix.lower() in extensions
])

if len(images) != 700:
    raise ValueError(f"Expected 700 images, found {len(images)}")

choices = (
    ["original"] * 140
    + ["bright"] * 140
    + ["blur"] * 140
    + ["noise"] * 140
    + ["contrast"] * 140
)
random.shuffle(choices)

for split in ["train", "val", "test"]:
    (destination / "images" / split).mkdir(parents=True)
    (destination / "labels" / split).mkdir(parents=True)

manifest = []

for img, variant in zip(images, choices):
    label = source / "labels" / "train" / (img.stem + ".txt")

    if not label.exists():
        raise FileNotFoundError(str(label))

    image = cv2.imread(str(img))

    if image is None:
        raise ValueError("Cannot read image: " + str(img))

    if variant == "original":
        output_image = image
    elif variant == "bright":
        output_image = cv2.convertScaleAbs(image, alpha=1.2, beta=25)
    elif variant == "blur":
        output_image = cv2.GaussianBlur(image, (5, 5), 1.2)
    elif variant == "noise":
        noise = np.random.normal(0, 10, image.shape).astype(np.float32)
        output_image = np.clip(
            image.astype(np.float32) + noise, 0, 255
        ).astype(np.uint8)
    else:
        output_image = cv2.convertScaleAbs(image, alpha=0.7, beta=20)

    if variant == "original":
        new_name = img.name
    else:
        new_name = img.stem + "__" + variant + img.suffix

    output_path = destination / "images" / "train" / new_name
    if not cv2.imwrite(str(output_path), output_image):
        raise OSError(f"Could not save augmented image: {output_path}")

    new_label = destination / "labels" / "train" / (Path(new_name).stem + ".txt")
    shutil.copy2(label, new_label)

    manifest.append([new_name, img.name, variant])

for split in ["val", "test"]:
    for img in (source / "images" / split).iterdir():
        if img.suffix.lower() not in extensions:
            continue

        label = source / "labels" / split / (img.stem + ".txt")
        shutil.copy2(img, destination / "images" / split / img.name)
        shutil.copy2(label, destination / "labels" / split / label.name)

yaml_text = f"""path: {destination.resolve().as_posix()}
train: images/train
val: images/val
test: images/test

names:
  0: polyp
"""

(destination / "data.yaml").write_text(yaml_text)

with open(destination / "augmentation_manifest.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["new_image", "source_image", "augmentation"])
    writer.writerows(manifest)

print("Balanced Experiment B dataset created!")

for variant in ["original", "bright", "blur", "noise", "contrast"]:
    count = sum(1 for row in manifest if row[2] == variant)
    print(variant, ":", count)

for split in ["train", "val", "test"]:
    count = len(list((destination / "images" / split).iterdir()))
    print(split, "images:", count)

print("Total training images:", len(manifest))
print("Random seed: 42")
