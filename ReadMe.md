# MedAI — AI-Powered Endoscopy Polyp Detection

**Real-time colorectal polyp detection in colonoscopy frames using a YOLOv8 object detector, wrapped in an interactive Streamlit application.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Medical AI](https://img.shields.io/badge/Medical%20AI-Research-1e3a8a?style=for-the-badge)
![License](https://img.shields.io/badge/License-Not%20Specified-lightgrey?style=for-the-badge)

> **Disclaimer:** MedAI is a research and educational project. It is **not** a certified medical device and should never be used as a substitute for professional medical diagnosis.

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Features](#features)
- [System Architecture](#system-architecture)
- [Complete Workflow](#complete-workflow)
- [Model Details](#model-details)
- [Dataset](#dataset)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Training Pipeline](#training-pipeline)
- [Performance](#performance)
- [Streamlit Application](#streamlit-application)
- [Screenshots](#screenshots)
- [Key Components](#key-components)
- [Dependencies](#dependencies)
- [Current Limitations](#current-limitations)
- [Future Improvements](#future-improvements)
- [Contributing](#contributing)
- [License](#license)
- [Authors](#authors)
- [Acknowledgements](#acknowledgements)

---

## Overview

MedAI is a deep learning system built to detect colorectal polyps in colonoscopy (endoscopy) images. It fine-tunes a YOLOv8s object detection model on the polyp-annotated subset of the HyperKvasir dataset, then exposes the trained model through a Streamlit web interface where a clinician or researcher can upload a frame and get bounding-box detections with confidence scores back almost instantly.

**Why this matters:** Colonoscopy is still the gold-standard procedure for catching colorectal polyps before they turn into cancer, but spotting them is a demanding, attention-heavy task. It's easy to miss something small or oddly lit during a long procedure. Tools like MedAI aren't meant to replace the endoscopist — they're meant to act as a second pair of eyes, flagging regions worth a closer look so the physician can make the final call.

This project was built end-to-end: dataset curation, converting annotations into YOLO format, transfer-learning-based training, validation, and deployment as a CPU-friendly web app that doesn't require any special hardware to run.

---

## Problem Statement

Colonoscopy screening depends heavily on the endoscopist's ability to spot small, subtle, sometimes low-contrast polyps in a continuous video feed in real time. That creates a few recurring challenges:

- **Missed polyps.** Small, flat, or poorly lit polyps are easy to overlook mid-procedure, and missed polyps are a real contributor to interval colorectal cancers.
- **Physician fatigue.** Long procedure lists and repetitive visual scanning wear people down over a shift, and fatigue increases error rates.
- **Real-time constraints.** Whatever assistive system gets used has to keep pace with a live or near-live workflow, ideally without needing specialized hardware.
- **A case for AI assistance.** A consistent, always-attentive detection layer can act as decision support — surfacing candidate regions for the physician to confirm, not making the call itself.

MedAI addresses this with an object-detection pipeline that draws bounding boxes and confidence scores around suspected polyps in an uploaded endoscopy frame.

---

## Features

- AI-powered polyp detection using a fine-tuned YOLOv8 model
- Interactive Streamlit web interface
- Adjustable confidence threshold slider
- Adjustable IoU threshold slider (for non-max suppression)
- Bounding-box visualization drawn directly on the uploaded image
- Per-detection confidence scoring, toggleable on or off
- A detection statistics tab (confidence distribution, detection area table)
- Expandable per-polyp detail cards (location, size, area, confidence)
- Download button for the annotated result image (PNG)
- Forced CPU inference support (no GPU required to run the app)
- Responsive, tabbed UI (Detection / Statistics / Documentation)
- Built-in in-app documentation tab

---

## System Architecture

```mermaid
flowchart TD
    A[Input Endoscopy Image] --> B[Image Upload via Streamlit]
    B --> C[Convert to NumPy Array]
    C --> D[YOLOv8 Inference - CPU]
    D --> E[Bounding Box + Confidence Extraction]
    E --> F[Visualization - OpenCV Drawing]
    F --> G[Streamlit Result Display]
    G --> H[Statistics Tab]
    G --> I[Download Annotated Image]
```

---

## Complete Workflow

```mermaid
flowchart LR
    A[HyperKvasir Dataset] --> B[Extract Polyp-Related Images]
    B --> C[Convert bounding-boxes.json to YOLO TXT format]
    C --> D[Train/Val Split - 80/20]
    D --> E[Generate data.yaml]
    E --> F[Train YOLOv8s - 25 Epochs, imgsz 640]
    F --> G[Validate on Val Set]
    G --> H[Determine Optimal Confidence Threshold via F1 Curve]
    H --> I[Save best.pt Weights]
    I --> J[Load Model in Streamlit App]
    J --> K[Live Inference on Uploaded Images]
```

---

## Model Details

| Aspect | Detail |
|---|---|
| **Base Model** | `yolov8s.pt` (YOLOv8 "small") |
| **Framework** | [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) |
| **Learning Strategy** | Transfer learning — fine-tuned from COCO-pretrained weights |
| **Input Size** | 640 × 640 pixels |
| **Classes** | 1 (`polyp`) |
| **Epochs** | 25 |
| **Output** | Bounding boxes (`xyxy`), class ID, and confidence score per detection |
| **Loss Components** | `box_loss`, `cls_loss`, `dfl_loss` (standard YOLOv8 detection losses, as logged during training) |
| **Final Model Size** | ~22.5 MB (`best.pt` / `last.pt`, per training logs) |
| **Model Parameters** | 11,125,971 (fused, per Ultralytics validation summary) |
| **Training Hardware** | Kaggle notebook, Tesla T4 GPU |
| **Inference Hardware (App)** | Forced CPU execution (`torch.cuda.is_available` patched to `False`, `device='cpu'`) — a workaround referenced in the app for a GeForce 940MX GPU incompatibility |

---

## Dataset

| Aspect | Detail |
|---|---|
| **Dataset Name** | HyperKvasir (`the-hyper-kvasir-dataset`) |
| **Subset Used** | `segmented-images` (curated, bounding-box-annotated subset) |
| **Total Curated Images** | 1,000 |
| **Annotation Format (Source)** | `bounding-boxes.json` with polygon `points`, converted to YOLO format (`class_id x_center y_center width height`) using min/max coordinates of each polygon |
| **Classes** | 1 — `polyp` |
| **Train/Val Split** | 800 train / 200 val (80% / 20%, `random_state=42`) |
| **Segmentation Masks** | Present in the raw HyperKvasir `segmented-images/masks` directory, but not used in this project — bounding boxes derived from polygon extremes were used instead of the mask data directly |
| **Broader Raw Dataset** | The full HyperKvasir archive also contains labeled/unlabeled images and labeled videos across upper-GI and lower-GI findings (e.g., ulcerative colitis, esophagitis, hemorrhoids). An earlier notebook step scanned all folders containing "polyp" (from `polyps` and `dyed-lifted-polyps` directories, totaling 2,205 files) to build a consolidated `polyps_dataset.zip`, though the final training run used the curated 1,000-image `segmented-images` subset |
| **Data Augmentation** | Not explicitly configured in the notebook — Ultralytics' default YOLOv8 training-time augmentations apply unless otherwise disabled |
| **Bounding Boxes** | Yes, generated from polygon annotations |

---

## Tech Stack

| Category | Technology |
|---|---|
| **Language** | Python 3.11 |
| **Deep Learning Framework** | PyTorch (via Ultralytics) |
| **Object Detection Framework** | Ultralytics YOLOv8 (`yolov8s`) |
| **Computer Vision** | OpenCV (`cv2`) |
| **Web App / Deployment** | Streamlit |
| **Data Handling** | NumPy, Pandas |
| **Image Handling** | Pillow (`PIL`) |
| **Config Handling** | PyYAML |
| **Dataset Splitting** | scikit-learn (`train_test_split`) |
| **Notebook Environment** | Kaggle Notebook (kernel: Python 3 / ipykernel) |

---

## Project Structure

```
MedAI/
│
├── app.py                       # Streamlit web application (inference UI)
├── DLT_PROJECT_NOTEBOOK.ipynb   # End-to-end notebook: data prep, training, validation
├── best.pt                      # Trained YOLOv8 weights (required at runtime, not included)
├── requirements.txt             # Not available in the uploaded project
└── README.md                    # Project documentation (this file)
```

> **Note:** `best.pt` is loaded by `app.py` via `YOLO('best.pt')` but wasn't included among the uploaded project files. You'll need to supply your own trained weights (for example, exported from the notebook's `polyp_detection_phase3/yolov8s_final_run/weights/best.pt`) for the app to run.

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/medai-polyp-detection.git
cd medai-polyp-detection

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install streamlit numpy pillow opencv-python pandas ultralytics torch

# 4. Place your trained YOLOv8 weights file in the project root
#    (rename it to best.pt, or update the path in app.py)

# 5. Launch the Streamlit app
streamlit run app.py
```

> A pinned `requirements.txt` wasn't part of the uploaded project — the command above lists the packages directly imported in `app.py` and the notebook.

---

## Usage

1. **Launch the app** with `streamlit run app.py`.
2. **Upload an image** — go to the *Detection* tab and upload a `.jpg`, `.jpeg`, `.png`, or `.bmp` colonoscopy frame.
3. **Adjust thresholds** — use the sidebar sliders to set the confidence threshold and IoU threshold for detection sensitivity and box suppression.
4. **Run detection** — click "Detect Polyps" to run YOLOv8 inference on the uploaded image (CPU).
5. **Review results** — check the annotated image, summary metrics (polyps found, average/max confidence), and the expandable per-polyp detail cards.
6. **Check statistics** — switch to the *Statistics* tab for a tabular breakdown of confidence scores and detection areas.
7. **Download results** — click "Download Annotated Image" to save the result as a PNG.

---

## Training Pipeline

1. **Data extraction** — recursively scanned the raw HyperKvasir archive for any folder containing "polyp" in its name and consolidated matching files into a single ZIP archive for downstream use.
2. **Data preprocessing** — loaded `bounding-boxes.json` from the `segmented-images` subset, converted polygon coordinates into YOLO-format normalized `(x_center, y_center, width, height)` labels, and wrote per-image `.txt` annotation files.
3. **Train/val split** — split the 1,000 annotated images into 800 training / 200 validation images using `train_test_split` (`test_size=0.2`, `random_state=42`).
4. **Config generation** — programmatically generated a `data.yaml` file pointing to the train/val image directories with `nc: 1` and `names: ['polyp']`.
5. **Transfer learning / training** — fine-tuned the COCO-pretrained `yolov8s.pt` model for 25 epochs at `imgsz=640` using Ultralytics' `model.train()` API.
6. **Validation** — ran `model.val()` on the held-out validation split, producing precision, recall, mAP@0.5, and mAP@0.5:0.95, plus confusion matrix and PR/F1 curve plots.
7. **Threshold tuning** — analyzed the F1-score-vs-confidence curve to find an optimal operating threshold (peak F1 at confidence ≈ 0.697).
8. **Inference / batch testing** — ran predictions on individual validation images (including previously "failed" cases at a lower confidence) and a 50-image batch at the tuned threshold to sanity-check results visually.
9. **Deployment** — loaded the resulting `best.pt` weights into the Streamlit app for interactive, CPU-based inference.

---

## Performance

Metrics below come directly from the notebook's Ultralytics validation run (`model.val()`) on the 200-image validation split (211 ground-truth polyp instances):

| Metric | Value |
|---|---|
| **Precision (Box)** | 0.893 |
| **Recall (Box)** | 0.806 |
| **mAP@0.5** | 0.904 |
| **mAP@0.5:0.95** | 0.693 |
| **F1-Score (peak, from F1-confidence curve)** | ~0.86 at confidence ≈ 0.697 |
| **Inference Speed (GPU, training env.)** | ~4.1 ms per image (Tesla T4) |
| **Inference Speed (CPU, deployed app)** | Reported qualitatively in the project |

> The stated target during development was mAP@0.5 > 0.90, which the final model met at 0.904.

> **Note on the app's sidebar:** the Streamlit sidebar displays a static line citing "Accuracy: 95.3%." That number doesn't correspond to any metric actually computed in the training notebook — it looks like placeholder or marketing text rather than a measured result. The validated metrics above, from `model.val()`, are the real numbers this project produced.

---

## Streamlit Application

`app.py` implements a three-tab Streamlit interface:

- **Sidebar**
  - Static model information card (architecture, dataset, listed accuracy figure)
  - Confidence threshold slider (0.0–1.0, default 0.5)
  - IoU threshold slider (0.0–1.0, default 0.45)
  - "Show Confidence Scores" checkbox
  - About / feature summary section

- **Detection tab**
  - Image uploader (`jpg`, `jpeg`, `png`, `bmp`)
  - Original image preview with width/height/format metrics
  - "Detect Polyps" button that triggers YOLOv8 inference
  - Annotated result image with bounding boxes and confidence labels drawn via OpenCV
  - Summary metrics: polyps found, average confidence, max confidence
  - Expandable per-detection cards showing location, size, area, and a heuristic risk note (e.g., "High confidence detection — Recommend biopsy" for confidence > 0.8) — UI text only, not a clinical recommendation
  - "Download Annotated Image" button (PNG export)

- **Statistics tab**
  - Table of per-detection confidence scores
  - Table of per-detection bounding-box areas (px²)
  - Aggregate metrics: total detections, average/min/max confidence

- **Documentation tab**
  - In-app usage guide, model architecture summary, performance metrics, dataset description, and a research-use disclaimer

- **Session state & model caching**
  - `st.session_state` tracks whether an image has been processed, the last result image, and the current detections list, so results persist across reruns within a session.
  - The YOLOv8 model is loaded once via `@st.cache_resource` to avoid reloading on every interaction.

- **CPU inference**
  - `CUDA_VISIBLE_DEVICES` is cleared and `torch.cuda.is_available` is monkey-patched to `False` before the model loads, and inference calls explicitly pass `device='cpu'` — this keeps the app running on machines without a compatible GPU.

---

## Screenshots

> Screenshots weren't included in the uploaded project. Suggested placeholders for your repository:

```
images/homepage.png     # Landing view of the Detection tab
images/result.png       # Annotated detection result with bounding boxes
images/statistics.png   # Statistics tab with confidence/area tables
```

---

## Key Components

<details>
<summary><strong>app.py</strong> — Streamlit inference application</summary>

Handles model loading (cached, CPU-forced), image upload, YOLOv8 inference, OpenCV-based bounding-box visualization, session-state management, the tabbed UI (Detection / Statistics / Documentation), and PNG export of annotated results.
</details>

<details>
<summary><strong>DLT_PROJECT_NOTEBOOK.ipynb</strong> — End-to-end training notebook</summary>

Covers dataset extraction from HyperKvasir, JSON-to-YOLO annotation conversion, `data.yaml` generation, YOLOv8s transfer-learning training (25 epochs), validation with Ultralytics' `model.val()`, F1/PR curve analysis for threshold tuning, and batch inference sanity checks.
</details>

<details>
<summary><strong>YOLO Model (best.pt)</strong> — Trained detector weights</summary>

The fine-tuned YOLOv8s checkpoint produced at the end of training (`polyp_detection_phase3/yolov8s_final_run/weights/best.pt` in the notebook). Loaded by both the notebook's inference cells and the Streamlit app.
</details>

<details>
<summary><strong>Inference Pipeline</strong></summary>

Uploaded image → NumPy array → `model.predict(source, conf, iou, device='cpu')` → per-box coordinates, confidence, and class extracted from `results.boxes` → bounding boxes and labels drawn with OpenCV.
</details>

<details>
<summary><strong>Visualization</strong></summary>

Green rectangles (`cv2.rectangle`) mark detected polyps; an optional filled label background plus confidence text (`cv2.putText`) is drawn above each box when "Show Confidence Scores" is enabled.
</details>

<details>
<summary><strong>Statistics Module</strong></summary>

Builds Pandas DataFrames of per-detection confidence and bounding-box area, rendered as Streamlit tables, alongside aggregate min/max/average confidence metrics.
</details>

---

## Dependencies

Inferred directly from the imports in `app.py` and `DLT_PROJECT_NOTEBOOK.ipynb`:

- `streamlit`
- `numpy`
- `pandas`
- `Pillow` (`PIL`)
- `opencv-python` (`cv2`)
- `ultralytics` (YOLOv8, installed via `pip install ultralytics` in the notebook)
- `torch`
- `PyYAML` (`yaml`)
- `scikit-learn` (`train_test_split`, used during data preparation only)

A pinned `requirements.txt` file wasn't available in the uploaded project.

---

## Current Limitations

- **Single-image inference only** — the app processes one uploaded frame at a time; there's no live video or streaming endoscopy support yet.
- **CPU-only inference in the deployed app** — inference is explicitly forced onto CPU, which is slower than the GPU speeds seen during training and validation.
- **Requires externally supplied trained weights** — `best.pt` has to be provided by the user; it isn't bundled with the app code.
- **Single anomaly class** — the model is trained to detect only `polyp`; it doesn't classify polyp type, other GI pathologies, or severity.
- **Static, unverified accuracy claim in the UI** — the sidebar's "95.3%" accuracy figure isn't backed by any metric computed in the notebook.
- **Heuristic, non-clinical risk labels** — the "Recommend biopsy" / "Monitor closely" messages shown per detection are simple confidence-based UI text, not clinically validated triage logic.

---

## Future Improvements

- Real-time video/stream inference for live colonoscopy feeds
- Cloud deployment (e.g., containerized deployment with GPU-backed inference)
- Expansion to additional GI anomaly classes beyond polyps (e.g., ulcerative colitis, esophagitis findings already present in HyperKvasir)
- Upgrading to larger YOLO variants (e.g., YOLOv8m/l/x) for higher accuracy where compute allows
- Severity/risk grading grounded in clinical criteria rather than raw confidence heuristics
- Integration into clinical/endoscopy review workflows with proper regulatory and validation pathways

---

## Contributing

Contributions are welcome.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a pull request

Please open an issue first to discuss significant changes.

---

## License

No license file was included in the uploaded project. Consider adding an [MIT License](https://choosealicense.com/licenses/mit/) or a license appropriate for your intended use before publishing.

---

## Authors

Not available in the uploaded project (no project report was included among the uploaded files to pull author names from).

---

## Acknowledgements

- [HyperKvasir Dataset](https://osf.io/mkzcq/) — source of the annotated polyp images used for training
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) — object detection framework and pretrained weights
- [Streamlit](https://streamlit.io/) — web application framework
- [OpenCV](https://opencv.org/) — image processing and visualization
- [PyTorch](https://pytorch.org/) — deep learning backend

---

<div align="center">

**MedAI — Endoscopy Polyp Detection System**
*Developed for academic/research purposes*

</div>