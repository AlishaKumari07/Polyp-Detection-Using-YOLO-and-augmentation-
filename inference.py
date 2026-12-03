from __future__ import annotations

import csv
from pathlib import Path
from typing import TypeAlias

from PIL import Image
from ultralytics import YOLO
from ultralytics.engine.results import Results


ROOT = Path(__file__).resolve().parent
ImageSource: TypeAlias = str | Path | Image.Image


def default_checkpoint() -> Path:
    trained_checkpoints = list((ROOT / "runs" / "detect").glob("polyp*/weights/best.pt"))
    completed_checkpoints = []
    for checkpoint in trained_checkpoints:
        results_file = checkpoint.parent.parent / "results.csv"
        if results_file.is_file():
            with results_file.open(encoding="utf-8", newline="") as file:
                if sum(1 for _ in csv.reader(file)) > 2:
                    completed_checkpoints.append(checkpoint)
    if completed_checkpoints:
        return max(completed_checkpoints, key=lambda path: path.stat().st_mtime)

    existing_checkpoints = [
        ROOT / "Kvasir-SEG" / "runs" / "detect" / "train-3" / "weights" / "best.pt",
        ROOT / "Kvasir-SEG" / "yolo11n.pt",
    ]
    for checkpoint in existing_checkpoints:
        if checkpoint.is_file():
            return checkpoint
    if trained_checkpoints:
        return max(trained_checkpoints, key=lambda path: path.stat().st_mtime)
    raise FileNotFoundError(
        "No trained or pretrained checkpoint was found. Run `python train.py` first."
    )


def load_model(weights: str | Path | None = None) -> YOLO:
    checkpoint = Path(weights) if weights is not None else default_checkpoint()
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint}")
    return YOLO(str(checkpoint))


def predict_image(
    model: YOLO,
    source: ImageSource,
    *,
    confidence: float = 0.2,
    image_size: int = 640,
) -> Results:
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0 and 1.")
    if image_size < 1:
        raise ValueError("image_size must be positive.")
    results = model.predict(
        source=source,
        imgsz=image_size,
        conf=confidence,
        verbose=False,
    )
    if not results:
        raise RuntimeError("The model returned no prediction results.")
    return results[0]
