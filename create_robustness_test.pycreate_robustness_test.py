
from pathlib import Path
import cv2
import numpy as np
import shutil

source = Path("Kvasir-SEG/research_split_70_15_15")
destination = Path("Kvasir-SEG/research_robustness_test")

if destination.exists():
    raise FileExistsError("Robustness folder already exists. Stopping.")

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
image_dir = source / "images" / "test"
label_dir = source / "labels" / "test"

conditions = ["blur", "dark", "low_contrast", "noise"]

images = sorted([
    p for p in image_dir.iterdir()
    if p.suffix.lower() in extensions
])

if len(images) != 150:
    raise ValueError(f"Expected 150 test images, found {len(images)}")

rng = np.random.default_rng(42)

for condition in conditions:
    root = destination / condition
    out_images = root / "images" / "test"
    out_labels = root / "labels" / "test"

    out_images.mkdir(parents=True)
    out_labels.mkdir(parents=True)

    for img in images:
        label = label_dir / (img.stem + ".txt")

        if not label.exists():
            raise FileNotFoundError(str(label))

        image = cv2.imread(str(img))

        if image is None:
            raise ValueError("Cannot read: " + str(img))

        if condition == "blur":
            result = cv2.GaussianBlur(image, (5, 5), 1.2)

        elif condition == "dark":
            result = cv2.convertScaleAbs(
                image, alpha=0.7, beta=-20
            )

        elif condition == "low_contrast":
            result = cv2.convertScaleAbs(
                image, alpha=0.7, beta=40
            )

        else:
            noise = rng.normal(
                0, 15, image.shape
            ).astype(np.float32)

            result = np.clip(
                image.astype(np.float32) + noise,
                0, 255
            ).astype(np.uint8)

        output_path = out_images / img.name
        if not cv2.imwrite(str(output_path), result):
            raise OSError(f"Could not save robustness image: {output_path}")

        shutil.copy2(
            label, out_labels / label.name
        )

    yaml_text = f"""path: {root.resolve().as_posix()}
test: images/test
names:
  0: polyp
"""

    (root / "data.yaml").write_text(yaml_text)

    print(condition, ":", len(images), "images created")

print("Robustness datasets created successfully!")
print("Total degraded images:", len(images) * len(conditions))
