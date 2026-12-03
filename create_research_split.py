from pathlib import Path
import random
import shutil
import csv

source = Path("Kvasir-SEG/yolo_dataset")
destination = Path("Kvasir-SEG/research_split_70_15_15")

if destination.exists():
    print("Research folder already exists. Stopping.")
    raise SystemExit

pairs = []

for split in ["train", "val"]:
    image_dir = source / "images" / split
    label_dir = source / "labels" / split

    for img in image_dir.iterdir():
        if img.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        label = label_dir / (img.stem + ".txt")

        if not label.exists():
            raise FileNotFoundError(str(label))

        pairs.append((img, label, split))

if len(pairs) != 1000:
    raise ValueError("Expected 1000 images, found " + str(len(pairs)))

names = [p[0].stem for p in pairs]
if len(names) != len(set(names)):
    raise ValueError("Duplicate filenames found")

random.seed(42)
random.shuffle(pairs)

splits = {}
splits["train"] = pairs[:700]
splits["val"] = pairs[700:850]
splits["test"] = pairs[850:1000]

manifest = []

for split, items in splits.items():
    image_out = destination / "images" / split
    label_out = destination / "labels" / split

    image_out.mkdir(parents=True)
