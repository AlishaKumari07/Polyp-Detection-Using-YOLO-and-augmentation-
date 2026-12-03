from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from typing import Literal

import cv2
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO
from ultralytics.engine.results import Results

from inference import predict_image


AugmentationName = Literal[
    "Brightness-Adjusted Image",
    "Blurred Image",
    "Noisy Image",
    "Reduced-Contrast Image",
]
AugmentationMode = Literal["Research Mode", "Strong Visual Demonstration Mode"]

ORIGINAL_IMAGE = "Original Image"
AUGMENTATION_NAMES: tuple[AugmentationName, ...] = (
    "Brightness-Adjusted Image",
    "Blurred Image",
    "Noisy Image",
    "Reduced-Contrast Image",
)


def augmentation_parameters(
    augmentation: AugmentationName,
    mode: AugmentationMode,
    intensity: int = 100,
) -> dict[str, float | int | bool]:
    if not 0 <= intensity <= 100:
        raise ValueError("intensity must be between 0 and 100.")

    if mode == "Research Mode":
        research_parameters: dict[AugmentationName, dict[str, float | int | bool]] = {
            "Brightness-Adjusted Image": {"alpha": 1.2, "beta": 25},
            "Blurred Image": {"kernel_size": 5, "sigma": 1.2},
            "Noisy Image": {"standard_deviation": 10.0},
            "Reduced-Contrast Image": {
                "alpha": 0.7,
                "beta": 20,
                "mean_centered": False,
            },
        }
        return research_parameters[augmentation].copy()

    if mode != "Strong Visual Demonstration Mode":
        raise ValueError(f"Unsupported augmentation mode: {mode}")

    strength = intensity / 100
    if augmentation == "Brightness-Adjusted Image":
        return {"alpha": 1.0 + 0.8 * strength, "beta": 60 * strength}
    if augmentation == "Blurred Image":
        return {
            "kernel_size": 1 + 2 * round(15 * strength),
            "sigma": 8.0 * strength,
        }
    if augmentation == "Noisy Image":
        return {"standard_deviation": 60.0 * strength}
    if augmentation == "Reduced-Contrast Image":
        return {"alpha": 1.0 - 0.75 * strength, "mean_centered": True}
    raise ValueError(f"Unsupported image augmentation: {augmentation}")


def _rgb_array(image: Image.Image) -> np.ndarray:
    return np.array(image.convert("RGB"), dtype=np.uint8, copy=True)


def brightness_adjusted_image(
    image: Image.Image,
    *,
    alpha: float,
    beta: float,
) -> Image.Image:
    adjusted = cv2.convertScaleAbs(_rgb_array(image), alpha=alpha, beta=beta)
    return Image.fromarray(adjusted)


def blurred_image(
    image: Image.Image,
    *,
    kernel_size: int,
    sigma: float,
) -> Image.Image:
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("Gaussian blur kernel size must be a positive odd number.")
    blurred = cv2.GaussianBlur(
        _rgb_array(image),
        (kernel_size, kernel_size),
        sigmaX=sigma,
    )
    return Image.fromarray(blurred)


def noisy_image(
    image: Image.Image,
    *,
    standard_deviation: float,
    seed: int,
) -> Image.Image:
    pixels = _rgb_array(image).astype(np.float32)
    noise = np.random.default_rng(seed).normal(
        0,
        standard_deviation,
        pixels.shape,
    )
    noisy_pixels = np.clip(pixels + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy_pixels)


def reduced_contrast_image(
    image: Image.Image,
    *,
    alpha: float,
    beta: float = 20,
    mean_centered: bool = False,
) -> Image.Image:
    pixels = _rgb_array(image)
    if mean_centered:
        mean = float(pixels.mean())
        adjusted = mean + alpha * (pixels.astype(np.float32) - mean)
        return Image.fromarray(np.clip(adjusted, 0, 255).astype(np.uint8))
    return Image.fromarray(cv2.convertScaleAbs(pixels, alpha=alpha, beta=beta))


def apply_augmentation(
    image: Image.Image,
    augmentation: AugmentationName,
    *,
    mode: AugmentationMode = "Research Mode",
    intensity: int = 100,
    seed: int = 0,
) -> Image.Image:
    parameters = augmentation_parameters(augmentation, mode, intensity)
    if augmentation == "Brightness-Adjusted Image":
        return brightness_adjusted_image(
            image,
            alpha=float(parameters["alpha"]),
            beta=float(parameters["beta"]),
        )
    if augmentation == "Blurred Image":
        return blurred_image(
            image,
            kernel_size=int(parameters["kernel_size"]),
            sigma=float(parameters["sigma"]),
        )
    if augmentation == "Noisy Image":
        return noisy_image(
            image,
            standard_deviation=float(parameters["standard_deviation"]),
            seed=seed,
        )
    if augmentation == "Reduced-Contrast Image":
        return reduced_contrast_image(
            image,
            alpha=float(parameters["alpha"]),
            beta=float(parameters.get("beta", 20)),
            mean_centered=bool(parameters["mean_centered"]),
        )
    raise ValueError(f"Unsupported image augmentation: {augmentation}")


def _format_parameters(
    augmentation: AugmentationName,
    mode: AugmentationMode,
    intensity: int,
    parameters: Mapping[str, float | int | bool],
) -> str:
    if augmentation == "Brightness-Adjusted Image":
        description = (
            f"alpha = {float(parameters['alpha']):.2f}, "
            f"beta = {float(parameters['beta']):.0f}"
        )
    elif augmentation == "Blurred Image":
        description = (
            f"Gaussian kernel = {int(parameters['kernel_size'])} x "
            f"{int(parameters['kernel_size'])}, "
            f"sigma = {float(parameters['sigma']):.2f}"
        )
    elif augmentation == "Noisy Image":
        description = (
            "Gaussian noise, standard deviation = "
            f"{float(parameters['standard_deviation']):.1f}"
        )
    else:
        if bool(parameters["mean_centered"]):
            description = (
                f"alpha = {float(parameters['alpha']):.2f}, center = image mean"
            )
        else:
            description = (
                f"alpha = {float(parameters['alpha']):.2f}, "
                f"beta = {float(parameters['beta']):.0f}"
            )

    if mode == "Research Mode":
        return f"Research parameters (fixed): {description}"
    return f"Strong mode ({intensity}% intensity): {description}"


@st.cache_data(show_spinner=False)
def _cached_augmentation(
    image_bytes: bytes,
    augmentation: AugmentationName,
    mode: AugmentationMode,
    intensity: int,
) -> bytes:
    with Image.open(BytesIO(image_bytes)) as uploaded:
        original = uploaded.convert("RGB")
    seed = int.from_bytes(sha256(image_bytes).digest()[:8], byteorder="big")
    transformed = apply_augmentation(
        original,
        augmentation,
        mode=mode,
        intensity=intensity,
        seed=seed,
    )
    output = BytesIO()
    transformed.save(output, format="PNG")
    return output.getvalue()


def _zoom_center(image: Image.Image, zoom: float) -> Image.Image:
    if zoom <= 1:
        return image
    width, height = image.size
    crop_width = max(1, round(width / zoom))
    crop_height = max(1, round(height / zoom))
    left = (width - crop_width) // 2
    top = (height - crop_height) // 2
    return image.crop((left, top, left + crop_width, top + crop_height))


def _decode_detections(
    result: Results,
    class_names: Mapping[int, str] | Sequence[str],
) -> list[dict[str, str | float]]:
    detections = []
    for box in result.boxes:
        class_id = int(box.cls.item())
        class_name = (
            class_names[class_id]
            if not isinstance(class_names, Mapping)
            else class_names[class_id]
        )
        x_min, y_min, x_max, y_max = box.xyxy[0].tolist()
        detections.append(
            {
                "class": str(class_name),
                "confidence": round(float(box.conf.item()), 4),
                "x_min": round(x_min, 1),
                "y_min": round(y_min, 1),
                "x_max": round(x_max, 1),
                "y_max": round(y_max, 1),
            }
        )
    return detections


def _annotated_png(result: Results) -> bytes:
    annotated = Image.fromarray(result.plot()[:, :, ::-1]).convert("RGB")
    output = BytesIO()
    annotated.save(output, format="PNG")
    return output.getvalue()


def render_augmentation_lab(
    checkpoint: str | Path,
    model_loader: Callable[[str], YOLO],
) -> None:
    st.markdown(
        """
        <style>
        .st-key-augmentation-lab .lab-hero {
            background: linear-gradient(120deg, #eaf5ff, #e7f8f5);
            border-left: 5px solid #159a9c;
            border-radius: 12px;
            margin-bottom: 1rem;
            padding: 1rem 1.25rem;
        }
        .st-key-augmentation-lab .lab-hero h2 {
            color: #15516c;
            margin: 0;
        }
        .st-key-augmentation-lab .lab-note {
            background: #f1f8ff;
            border: 1px solid #c5dff2;
            border-left: 4px solid #3b82a0;
            border-radius: 10px;
            color: #254c63;
            margin: 0.75rem 0 1rem;
            padding: 0.8rem 1rem;
        }
        .st-key-augmentation-lab .lab-empty-state {
            background: #f0fbf8;
            border: 1px solid #9ed7c7;
            border-radius: 10px;
            color: #17665a;
            margin-top: 0.75rem;
            padding: 0.8rem 1rem;
            text-align: center;
        }
        .st-key-augmentation-lab [data-testid="stVerticalBlockBorderWrapper"] {
            background: #ffffff;
            border-color: #c9e2e8;
            border-radius: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.container(key="augmentation-lab"):
        st.markdown(
            """
            <div class="lab-hero">
              <h2>Image Augmentation</h2>
              <p>Explore how common image-quality variations change an endoscopy image.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="lab-note">
              Try a brighter, blurrier, noisier, or lower-contrast image and see how
              the existing YOLO detector responds.
            </div>
            """,
            unsafe_allow_html=True,
        )

        uploaded_image = st.file_uploader(
            "Upload a colonoscopy or endoscopy image",
            type=("jpg", "jpeg", "png", "webp"),
            key="augmentation_lab_upload",
        )
        if uploaded_image is None:
            st.markdown(
                """
                <div class="lab-empty-state">
                  Upload an image above to create its variations and compare detection results.
                </div>
                """,
                unsafe_allow_html=True,
            )
            return

        image_bytes = uploaded_image.getvalue()
        try:
            with Image.open(BytesIO(image_bytes)) as source:
                original = source.convert("RGB")
        except (
            UnidentifiedImageError,
            OSError,
            Image.DecompressionBombError,
        ) as error:
            st.error(f"Could not read {uploaded_image.name}: {error}")
            return

        image_key = sha256(image_bytes).hexdigest()
        mode = st.radio(
            "Augmentation mode",
            options=("Research Mode", "Strong Visual Demonstration Mode"),
            index=1,
            horizontal=True,
            key="augmentation_mode",
        )
        intensity = st.slider(
            "Transformation intensity",
            min_value=0,
            max_value=100,
            value=100,
            step=5,
            disabled=mode == "Research Mode",
            help=(
                "Strong mode scales from no change at 0% to the specified strong "
                "parameters at 100%. Research Mode always uses its fixed parameters."
            ),
        )

        generation_mode = st.radio(
            "Variation selection",
            options=("Generate all four", "Select one transformation"),
            horizontal=True,
            key="augmentation_generation_mode",
        )
        if generation_mode == "Generate all four":
            selected_augmentations = list(AUGMENTATION_NAMES)
        else:
            selected_augmentations = [
                st.selectbox(
                    "Transformation",
                    options=AUGMENTATION_NAMES,
                    key="augmentation_selection",
                )
            ]

        with st.spinner("Generating image variations..."):
            variant_bytes = {
                name: _cached_augmentation(image_bytes, name, mode, intensity)
                for name in selected_augmentations
            }
        variant_images = {
            name: Image.open(BytesIO(data)).convert("RGB")
            for name, data in variant_bytes.items()
        }

        if generation_mode == "Generate all four":
            preview_name = st.selectbox(
                "Transformation to compare with the original",
                options=selected_augmentations,
                key="augmentation_preview_selection",
            )
        else:
            preview_name = selected_augmentations[0]
        zoom = st.slider(
            "Preview zoom (center crop)",
            min_value=1.0,
            max_value=3.0,
            value=1.0,
            step=0.5,
            help="Zoom changes only the preview crop; transformations and inference use the full-size image.",
        )

        preview_parameters = augmentation_parameters(preview_name, mode, intensity)
        preview_details = _format_parameters(
            preview_name,
            mode,
            intensity,
            preview_parameters,
        )
        st.subheader("Side-by-side comparison")
        st.caption(
            f"{preview_details}. The full-resolution upload is transformed before "
            "any preview zoom is applied."
        )
        original_column, transformed_column = st.columns(2)
        with original_column:
            st.image(
                _zoom_center(original, zoom),
                caption=f"Original Image ({zoom:.1f}x preview)",
                width=320,
            )
        with transformed_column:
            st.image(
                _zoom_center(variant_images[preview_name], zoom),
                caption=f"{preview_name} ({zoom:.1f}x preview)",
                width=320,
            )

        st.subheader("Image variations")
        cards: list[tuple[str, Image.Image, bytes, str, str]] = [
            (
                ORIGINAL_IMAGE,
                original,
                image_bytes,
                "Original upload; no transformation applied.",
                uploaded_image.type or "application/octet-stream",
            )
        ]
        for name in selected_augmentations:
            parameters = augmentation_parameters(name, mode, intensity)
            cards.append(
                (
                    name,
                    variant_images[name],
                    variant_bytes[name],
                    _format_parameters(name, mode, intensity, parameters),
                    "image/png",
                )
            )

        columns = st.columns(min(3, len(cards)))
        safe_stem = re.sub(
            r"[^A-Za-z0-9._-]+",
            "_",
            Path(uploaded_image.name).stem,
        ).strip("._") or "endoscopy"
        mode_slug = re.sub(r"[^a-z0-9]+", "-", mode.lower()).strip("-")
        for index, (name, image, download_data, details, mime_type) in enumerate(cards):
            with columns[index % len(columns)]:
                with st.container(border=True):
                    st.markdown(f"#### {name}")
                    st.caption(details)
                    st.image(image, caption=name, width=200)
                    if name == ORIGINAL_IMAGE:
                        filename = Path(uploaded_image.name).name
                    else:
                        suffix = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
                        filename = f"{safe_stem}_{suffix}.png"
                    st.download_button(
                        f"Download {name}",
                        data=download_data,
                        file_name=filename,
                        mime=mime_type,
                        key=(
                            f"augmentation-download-{image_key[:12]}-"
                            f"{mode_slug}-{intensity}-{index}"
                        ),
                        width="stretch",
                    )

        st.divider()
        st.subheader("YOLO detection comparison")
        st.caption(
            "The existing cached model is run on the original and each displayed "
            "variation. Bounding boxes, detection counts, and confidence scores below "
            "come from actual inference."
        )
        comparison_key = (
            image_key,
            mode,
            intensity,
            tuple(selected_augmentations),
        )
        if st.button(
            "Run YOLO comparison",
            type="primary",
            key="augmentation-run-comparison",
        ):
            model = model_loader(str(checkpoint))
            inference_images = [(ORIGINAL_IMAGE, original)] + [
                (name, variant_images[name]) for name in selected_augmentations
            ]
            predictions = []
            progress = st.progress(0, text="Starting model comparison...")
            with st.spinner("Running the existing trained YOLO model..."):
                for index, (name, image) in enumerate(inference_images, start=1):
                    result = predict_image(model, image)
                    detections = _decode_detections(result, model.names)
                    scores = [float(detection["confidence"]) for detection in detections]
                    predictions.append(
                        {
                            "image_type": name,
                            "detections": detections,
                            "detection_count": len(detections),
                            "highest_confidence": max(scores) if scores else None,
                            "annotated_image": _annotated_png(result),
                        }
                    )
                    progress.progress(
                        index / len(inference_images),
                        text=f"Compared {name} ({index}/{len(inference_images)})...",
                    )
            progress.empty()
            st.session_state["augmentation_comparison"] = {
                "key": comparison_key,
                "predictions": predictions,
            }

        comparison = st.session_state.get("augmentation_comparison")
        if comparison and comparison["key"] == comparison_key:
            predictions = comparison["predictions"]
            comparison_rows = [
                {
                    "Image Type": prediction["image_type"],
                    "Detection Count": prediction["detection_count"],
                    "Highest Confidence": (
                        f"{prediction['highest_confidence']:.4f}"
                        if prediction["highest_confidence"] is not None
                        else "No detections"
                    ),
                }
                for prediction in predictions
            ]
            st.subheader("Comparison dashboard")
            st.table(comparison_rows)

            result_columns = st.columns(min(3, len(predictions)))
            for index, prediction in enumerate(predictions):
                with result_columns[index % len(result_columns)]:
                    with st.container(border=True):
                        st.markdown(f"#### {prediction['image_type']}")
                        st.image(
                            prediction["annotated_image"],
                            caption="YOLO prediction with bounding boxes",
                            width=200,
                        )
                        st.metric(
                            "Detection count",
                            prediction["detection_count"],
                        )
                        if prediction["detections"]:
                            st.dataframe(
                                prediction["detections"],
                                hide_index=True,
                                width="stretch",
                            )
                        else:
                            st.info("The model found no detections in this image.")
