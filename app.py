from __future__ import annotations

from collections.abc import Mapping, Sequence
from io import BytesIO
from typing import Any

import streamlit as st
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO
from ultralytics.engine.results import Results

from inference import default_checkpoint, load_model, predict_image
from image_augmentation import render_augmentation_lab
from prediction_history import (
    delete_prediction,
    get_prediction,
    list_predictions,
    
    prediction_count,
    save_prediction,
)


st.set_page_config(page_title="Polyp Detector", layout="wide")

DEFAULT_CONFIDENCE = 0.2

st.markdown(
    """
    <style>
    button[data-testid="stMainMenuItem-print"] { display: none !important; }
    div:has(> button[title="Copy version to clipboard"]) {
        display: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def cached_model(checkpoint: str) -> YOLO:
    return load_model(checkpoint)


def detection_details(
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


def annotated_jpeg(result: Results) -> bytes:
    image = Image.fromarray(result.plot()[:, :, ::-1]).convert("RGB")
    output = BytesIO()
    image.save(output, format="JPEG", quality=90, optimize=True)
    return output.getvalue()


st.title("Colonoscopy Polyp Detector")
detect_tab, augmentation_tab, history_tab = st.tabs(
    ["Image prediction", "Image Augmentation", "Prediction history"]
)

checkpoint = default_checkpoint()
with detect_tab:
    st.write("Upload a colonoscopy image to detect polyp bounding boxes.")
    with st.form("single_prediction_form"):
        uploaded_image = st.file_uploader(
            "Choose an image",
            type=("jpg", "jpeg", "png", "bmp", "webp"),
        )
        run_single = st.form_submit_button("Run prediction", type="primary")

    if run_single:
        if uploaded_image is None:
            st.warning("Choose an image before running a prediction.")
        else:
            try:
                image = Image.open(BytesIO(uploaded_image.getvalue())).convert("RGB")
            except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
                st.error(f"Could not read {uploaded_image.name}: {error}")
            else:
                with st.spinner("Running detection..."):
                    model = cached_model(str(checkpoint))
                    result = predict_image(
                        model,
                        image,
                        confidence=DEFAULT_CONFIDENCE,
                    )
                    detections = detection_details(result, model.names)
                    prediction_id = save_prediction(
                        source_filename=uploaded_image.name,
                        checkpoint=str(checkpoint),
                        confidence=DEFAULT_CONFIDENCE,
                        detections=detections,
                        annotated_image=annotated_jpeg(result),
                    )
                st.session_state["last_single_prediction_id"] = prediction_id

    last_prediction_id = st.session_state.get("last_single_prediction_id")
    if last_prediction_id:
        prediction = get_prediction(last_prediction_id)
        if prediction is not None:
            st.subheader(f"Detections: {len(prediction['detections'])}")
            st.image(
                prediction["annotated_image"],
                caption=f"Predictions for {prediction['source_filename']}",
                width=600,
            )
            if prediction["detections"]:
                st.dataframe(prediction["detections"], hide_index=True, width="stretch")
            else:
                st.info("No detections were found.")

with augmentation_tab:
    render_augmentation_lab(checkpoint, cached_model)

with history_tab:
    st.write("Review saved predictions from this app across sessions.")
    total_predictions = prediction_count()
    st.caption(
        f"{total_predictions} prediction(s) saved locally in "
        "`runs/prediction_history.sqlite3`."
    )
    if total_predictions == 0:
        st.info("Prediction history is empty. Run an image prediction first.")
    else:
        page_size = 25
        page_count = (total_predictions + page_size - 1) // page_size
        current_page = min(
            st.session_state.get("history_page", 0),
            page_count - 1,
        )
        previous_column, page_column, next_column = st.columns([1, 2, 1])
        with previous_column:
            if st.button("Previous", disabled=current_page == 0):
                st.session_state["history_page"] = current_page - 1
                st.rerun()
        with page_column:
            st.write(f"Page {current_page + 1} of {page_count}")
        with next_column:
            if st.button("Next", disabled=current_page + 1 >= page_count):
                st.session_state["history_page"] = current_page + 1
                st.rerun()

        history_rows = list_predictions(
            limit=page_size,
            offset=current_page * page_size,
        )
        history_labels = {
            item["id"]: (
                f"{item['created_at']} | {item['source_filename']} | "
                f"{len(item['detections'])} detection(s)"
            )
            for item in history_rows
        }
        selected_history_id = st.radio(
            "Saved prediction",
            options=list(history_labels),
            format_func=history_labels.__getitem__,
            key=f"history_selection_{current_page}",
            label_visibility="collapsed",
        )
        selected_prediction = get_prediction(selected_history_id)
        if selected_prediction is not None:
            st.image(
                selected_prediction["annotated_image"],
                caption=f"Saved result: {selected_prediction['source_filename']}",
                width="stretch",
            )
            if selected_prediction["detections"]:
                st.dataframe(
                    selected_prediction["detections"],
                    hide_index=True,
                    width="stretch",
                )
            else:
                st.info("No detections were recorded for this image.")
            if st.button("Delete selected history item"):
                delete_prediction(selected_history_id)
                st.session_state["history_page"] = min(
                    current_page,
                    max(0, (total_predictions - 2) // page_size),
                )
                st.rerun()
