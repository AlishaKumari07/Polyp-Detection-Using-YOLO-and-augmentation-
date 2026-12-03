from pathlib import Path
import random

import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent


def prepare_split_lists() -> None:
    images = sorted(
        path
        for suffix in ("*.jpg", "*.jpeg", "*.png")
        for path in (ROOT / "images").glob(suffix)
    )
    if len(images) < 2:
        raise ValueError(f"At least two CVC-ClinicDB images are required in {ROOT / 'images'}.")

    missing_labels = [
        ROOT / "labels" / f"{path.stem}.txt"
        for path in images
        if not (ROOT / "labels" / f"{path.stem}.txt").is_file()
    ]
    if missing_labels:
        raise FileNotFoundError(f"Missing YOLO label: {missing_labels[0]}")

    random.Random(42).shuffle(images)
    split_index = int(0.8 * len(images))
    split_folder = ROOT / "splits"
    split_folder.mkdir(exist_ok=True)
    (split_folder / "train.txt").write_text(
        "\n".join(f"./../images/{path.name}" for path in images[:split_index]),
        encoding="utf-8",
    )
    (split_folder / "val.txt").write_text(
        "\n".join(f"./../images/{path.name}" for path in images[split_index:]),
        encoding="utf-8",
    )


def main() -> None:
    weights = ROOT / "yolo11n.pt"
    data_config = ROOT / "cvc.yaml"
    prepare_split_lists()
    with data_config.open(encoding="utf-8") as file:
        data = yaml.safe_load(file)

    data["path"] = str(ROOT)
    model = YOLO(str(weights))
    model.train(
        data=data,
        epochs=30,
        imgsz=640,
        batch=8,
        workers=0,
        project=str(ROOT / "runs" / "detect"),
        name="train",
    )


if __name__ == "__main__":
    main()