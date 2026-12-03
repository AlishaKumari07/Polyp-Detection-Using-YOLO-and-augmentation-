from pathlib import Path

root = Path("Kvasir-SEG/yolo_dataset")

image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

errors = []
total = 0

for split in ["train", "val"]:
    image_dir = root / "images" / split
    label_dir = root / "labels" / split

    for img in image_dir.iterdir():
        if img.suffix.lower() not in image_exts:
            continue

        total += 1
        label = label_dir / f"{img.stem}.txt"

        if not label.exists():
            errors.append(f"Missing label: {img.name}")
            continue

        for line_no, line in enumerate(
            label.read_text().splitlines(), start=1
        ):
            parts = line.split()

            if len(parts) != 5:
                errors.append(f"Invalid format: {label.name}, line {line_no}")
                continue

            try:
                cls, x, y, w, h = map(float, parts)

                if cls != 0:
                    errors.append(f"Wrong class: {label.name}")

                if not all(0 <= v <= 1 for v in [x, y, w, h]):
                    errors.append(f"Coordinates outside 0-1: {label.name}")

                if w <= 0 or h <= 0:
                    errors.append(f"Invalid box size: {label.name}")

            except ValueError:
                errors.append(f"Non-numeric label: {label.name}")

print("Images checked:", total)
print("Errors found:", len(errors))

for error in errors[:20]:
    print(error)

if not errors:
    print("SUCCESS: All checked YOLO labels are valid!")
