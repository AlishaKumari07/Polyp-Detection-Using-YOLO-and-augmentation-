from pathlib import Path
import hashlib

root = Path("Kvasir-SEG/yolo_dataset")
image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

hashes = {}

for split in ["train", "val"]:
    image_dir = root / "images" / split

    for img in image_dir.iterdir():
        if img.suffix.lower() not in image_exts:
            continue

        file_hash = hashlib.sha256(img.read_bytes()).hexdigest()

        hashes.setdefault(file_hash, []).append(
            f"{split}/{img.name}"
        )

duplicates = {
    h: files for h, files in hashes.items()
    if len(files) > 1
}

print("Total images:", sum(len(v) for v in hashes.values()))
print("Duplicate groups:", len(duplicates))

for files in duplicates.values():
    print("Duplicate:", files)