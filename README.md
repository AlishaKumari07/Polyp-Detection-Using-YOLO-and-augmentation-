# Endoscopic Polyp Detector

This project trains a YOLO11n object detector on the prepared Kvasir-SEG dataset and uses the saved checkpoint for command-line predictions, a Streamlit app, and the inference notebook.

## Project contents

- `train.py`: trains YOLO11n using the Kvasir-SEG train/validation split.
- `inference.py`: shared checkpoint selection, model loading, and inference used by the app, CLI, and notebook.
- `predict.py`: predicts one image and saves an annotated copy.
- `app.py`: single-image prediction and persistent prediction history.
- `image_augmentation.py`: interactive image variations and cached YOLO comparison for the Image Augmentation page.
- `prediction_history.py`: stores prediction metadata, detection details, and annotated images in a local SQLite database.
- `notebooks/polyp_detection.ipynb`: prediction check on the held-out Kvasir split and a separate ETIS image.
- `Kvasir-SEG/yolo_dataset/`: prepared dataset, with 800 training and 200 validation images.
- `CVC-ClinicDB/train.py`: optional CVC-ClinicDB trainer that creates a deterministic, disjoint train/validation split.

The training and inference paths use Ultralytics' standard YOLO image preprocessing. The notebook and app load the same saved YOLO detection checkpoint.

## Setup (Windows PowerShell)

From the project directory:

```powershell
cd "C:\Users\PRATEEK KUMAR\Downloads\Dataset"
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Python 3.10 or newer is recommended. The project was checked with Python 3.14.8, Ultralytics 8.4.171, and CPU-only PyTorch. For a different Python version, replace `py -3.14` with the installed version, for example `py -3.12`.

## Train

Run a one-epoch smoke test:

```powershell
.\.venv\Scripts\python.exe train.py --epochs 1
```

For a normal training run (30 epochs by default):

```powershell
.\.venv\Scripts\python.exe train.py
```

Checkpoints are saved under `runs\detect\polyp*\weights\`. The app and CLI prefer the newest multi-epoch checkpoint; before one is available, they use the existing 30-epoch YOLO11 Kvasir checkpoint. A one-epoch run is a smoke test for the training and saving pipeline, not a production-quality model.

Optional parameters include `--imgsz 640`, `--batch 8`, `--device cpu`, and `--name my-run`. On Windows, data-loader workers default to zero.

## Notebook

Start Jupyter from the project directory and open `notebooks/polyp_detection.ipynb`:

```powershell
.\.venv\Scripts\jupyter.exe notebook notebooks\polyp_detection.ipynb
```

Run all cells to test a held-out Kvasir validation image and a separate ETIS image.

## App

Launch the local web app:

```powershell
.\.venv\Scripts\streamlit.exe run app.py --server.address 127.0.0.1
```

Open the local URL printed by Streamlit. In **Image prediction**, choose a JPG, PNG, BMP, or WEBP endoscopy image and click **Run prediction**. The app uses a fixed confidence threshold of 0.2.

Open **Image Augmentation** to preview or download the original, brightness-adjusted, blurred, noisy, and reduced-contrast images. Research Mode preserves the experiment parameters; Strong Visual Demonstration Mode applies stronger settings and provides an intensity slider. Compare the original with a selected variant at adjustable preview zoom, or generate and compare all four. YOLO comparisons use actual detections from the existing cached checkpoint.

The **Prediction history** tab keeps successful single-image predictions across app restarts in `runs\prediction_history.sqlite3`. Select a saved result to view its annotated image and detections; delete individual history entries when they are no longer needed. The database stores annotated images and prediction metadata, not the original uploads.

## Test an arbitrary image from PowerShell

Provide an image path; the annotated result is written beneath `runs\predictions\` unless `--output` is supplied:

```powershell
.\.venv\Scripts\python.exe predict.py "C:\path\to\your\image.jpg"
```

To choose another checkpoint or output path:

```powershell
.\.venv\Scripts\python.exe predict.py "C:\path\to\your\image.jpg" --weights "runs\detect\polyp\weights\best.pt" --output "runs\predictions\custom.jpg"
```

The detector reports bounding boxes and confidence scores; it does not produce pixel-wise segmentation masks.
