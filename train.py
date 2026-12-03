from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATASET_ROOT = ROOT / "Kvasir-SEG" / "yolo_dataset"
DATA_CONFIG = ROOT / "Kvasir-SEG" / "data.yaml"
INITIAL_WEIGHTS = ROOT / "Kvasir-SEG" / "yolo11n.pt"


def load_dataset_config() -> dict[str, object]:
    if not DATA_CONFIG.is_file():
        raise FileNotFoundError(f"Dataset config not found: {DATA_CONFIG}")
    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(f"Prepared dataset not found: {DATASET_ROOT}")

    with DATA_CONFIG.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a mapping in dataset config: {DATA_CONFIG}")

    config["path"] = str(DATASET_ROOT)
    for split in ("train", "val"):
        split_path = DATASET_ROOT / str(config[split])
        if not split_path.exists():
            raise FileNotFoundError(f"{split} data not found: {split_path}")
        config[split] = str(split_path)
    return config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a YOLO11 polyp detector on Kvasir-SEG.")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
    parser.add_argument("--workers", type=int, default=0, help="Data-loader workers (0 is Windows-safe).")
    parser.add_argument("--device", default=None, help="Ultralytics device, for example 0 or cpu.")
    parser.add_argument("--name", default="polyp", help="Run name under runs/detect.")
    args = parser.parse_args()
    if args.epochs < 1 or args.imgsz < 1 or args.batch < 1 or args.workers < 0:
        parser.error("epochs, imgsz, and batch must be positive; workers cannot be negative.")
    return args


def main() -> None:
    args = parse_args()
    if not INITIAL_WEIGHTS.is_file():
        raise FileNotFoundError(f"Initial YOLO11 weights not found: {INITIAL_WEIGHTS}")

    model = YOLO(str(INITIAL_WEIGHTS))
    with TemporaryDirectory(prefix="polyp-dataset-") as temp_dir:
        data_file = Path(temp_dir) / "data.yaml"
        data_file.write_text(
            yaml.safe_dump(load_dataset_config(), sort_keys=False),
            encoding="utf-8",
        )
        model.train(
            data=str(data_file),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            device=args.device,
            project=str(ROOT / "runs" / "detect"),
            name=args.name,
            plots=False,
        )

    best_weights = Path(model.trainer.best)
    if not best_weights.is_file():
        raise RuntimeError(f"Training completed without saving best weights: {best_weights}")
    print(f"Best checkpoint saved to: {best_weights}")


if __name__ == "__main__":
    main()
