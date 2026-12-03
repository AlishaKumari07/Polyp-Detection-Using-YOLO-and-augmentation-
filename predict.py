from __future__ import annotations

import argparse
from pathlib import Path

from inference import ROOT, load_model, predict_image


def _confidence(value: str) -> float:
    try:
        confidence = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a number between 0 and 1") from error
    if not 0.0 <= confidence <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return confidence


def _image_size(value: str) -> int:
    try:
        image_size = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a positive integer") from error
    if image_size < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return image_size


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the polyp detector on an image.")
    parser.add_argument("image", type=Path, help="Path to an image file.")
    parser.add_argument("--weights", type=Path, help="Optional YOLO checkpoint.")
    parser.add_argument(
        "--conf",
        type=_confidence,
        default=0.2,
        help="Confidence threshold from 0 to 1.",
    )
    parser.add_argument(
        "--imgsz",
        type=_image_size,
        default=640,
        help="Inference image size.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output image path (default: runs/predictions/<image-name>.jpg).",
    )
    args = parser.parse_args()

    image_path = args.image if args.image.is_absolute() else ROOT / args.image
    if not image_path.is_file():
        parser.error(f"Image file not found: {image_path}")

    model = load_model(args.weights)
    result = predict_image(
        model,
        image_path,
        confidence=args.conf,
        image_size=args.imgsz,
    )

    output_path = args.output
    if output_path is None:
        output_path = ROOT / "runs" / "predictions" / f"{image_path.stem}_prediction.jpg"
    elif not output_path.is_absolute():
        output_path = ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(filename=str(output_path))

    print(f"Detections: {len(result.boxes)}")
    for box in result.boxes:
        class_id = int(box.cls.item())
        score = float(box.conf.item())
        label = model.names[class_id]
        print(f"{label}: {score:.3f}")
    print(f"Annotated image saved to: {output_path}")


if __name__ == "__main__":
    main()
