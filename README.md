# Custom OCR Pipeline for Lab Reports
### YOLOv3 + Tesseract · AWS SageMaker / Google Colab

> Automatically detect and extract structured data from scanned medical lab reports using a custom-trained YOLOv3 object detector combined with Tesseract OCR — outputting a clean, editable CSV/Excel file.

---

## Table of Contents

1. [Overview](#overview)
2. [How It Works](#how-it-works)
3. [Project Structure](#project-structure)
4. [Dependencies](#dependencies)
5. [Setup](#setup)
6. [Usage](#usage)
7. [Training Your Own Model](#training-your-own-model)
8. [Evaluation](#evaluation)
9. [AWS / Google Colab Deployment](#aws--google-colab-deployment)
10. [Cost Estimate](#cost-estimate)
11. [Limitations & Known Issues](#limitations--known-issues)

---

## Overview

Lab reports from providers like Thyrocare contain tabular data (test names, values, units, reference ranges) that is difficult to extract reliably with generic OCR because the column layout varies per page and per provider. This pipeline solves that by:

1. **Detecting columns** with a custom YOLOv3 model trained to find the four fields of interest.
2. **Cropping** each detected region from the original image.
3. **Preprocessing** each crop (resize → grayscale → Gaussian blur → Otsu threshold → bitwise_not) to produce a clean binary image that Tesseract can read reliably.
4. **OCR-ing** each region with Tesseract and assembling the results into structured rows.
5. **Writing** the output to a CSV (or Excel) file for downstream use.

---

## How It Works

```
Input Image (lab report scan)
        │
        ▼
  ┌─────────────┐
  │  YOLOv3     │  ← custom-trained on lab report dataset
  │  Detector   │  → bounding boxes for each column region
  └─────────────┘
        │
        ▼  (one box per detected field on each row)
  ┌──────────────────────────────────────────────┐
  │  Preprocessing (per crop)                    │
  │  1. cv2.resize()  ×3  (blow up small crops)  │
  │  2. cv2.cvtColor()    (grayscale)             │
  │  3. GaussianBlur()    (smooth noise)          │
  │  4. threshold() + Otsu (white text/black bg)  │
  │  5. bitwise_not()     (flip → black text)     │
  └──────────────────────────────────────────────┘
        │
        ▼
  ┌─────────────┐
  │  Tesseract  │  --psm 7 (single line mode per cell)
  │  OCR        │  → raw text per region
  └─────────────┘
        │
        ▼
  Assemble rows → CSV / Excel
  ┌──────────────────┬───────┬─────────────────┬────────┐
  │ Test Name        │ Unit  │ Reference Range  │ Value  │
  ├──────────────────┼───────┼─────────────────┼────────┤
  │ Alkaline Phos..  │ U/L   │ 45-129           │ 67     │
  │ Bilirubin Total  │ mg/dl │ 0.3-1.2          │ 0.57   │
  │ ...              │ ...   │ ...              │ ...    │
  └──────────────────┴───────┴─────────────────┴────────┘
```

---

## Project Structure

```
custom_ocr/
├── Custom_OCR.py            # Main entry point
├── requirements.txt         # Python dependencies
├── README.md                # This file
│
├── model/                   # Model weights, config, and class names
│   ├── yolov3_custom.weights   ← place trained weights here
│   ├── yolov3_custom.cfg       ← YOLOv3 architecture config
│   └── classes.names           ← test_name, value, unit, reference_range
│
├── images/                  # Input lab report images
├── annotations/             # YOLO-format .txt labels (one per image)
├── output/                  # Generated CSV/XLSX results
│
└── utils/
    ├── dataset.py           # Task 2.1/2.2 — resize images + scaffold annotations
    ├── train_yolo.py        # Task 3.1 — PyTorch YOLOv3 training loop
    ├── detect.py            # Task 3.2/4 — run inference, extract bounding boxes
    ├── preprocess.py        # Resize/grayscale/blur/threshold/bitwise_not chain
    └── ocr.py               # Tesseract OCR + CSV writer + evaluation
```

---

## Dependencies

### System (not pip-installable)

```bash
# Tesseract OCR engine — required before pip installs
sudo apt-get update && sudo apt-get install -y tesseract-ocr
```

### Python

```bash
pip install -r requirements.txt
```

Key packages:

| Package | Purpose |
|---|---|
| `opencv-python` | Image loading, preprocessing, DNN inference |
| `pytesseract` | Python wrapper around Tesseract |
| `torch` / `torchvision` | YOLOv3 training loop |
| `numpy` | Array operations |
| `pandas` | CSV evaluation / output formatting |
| `boto3` / `sagemaker` | AWS deployment (optional) |

---

## Setup

### Local / Google Colab

```bash
# 1. Clone / download the project
git clone <your-repo-url>
cd custom_ocr

# 2. Install system dependency
sudo apt-get install -y tesseract-ocr

# 3. Install Python dependencies
pip install -r requirements.txt
```

**On Google Colab**, mount your Drive first so data and weights persist across sessions:

```python
from google.colab import drive
drive.mount('/content/drive')

# Recommended Drive layout:
# /content/drive/MyDrive/custom_ocr/
#   ├── datasets/
#   ├── models/
#   └── results/
```

---

## Usage

### Run the full pipeline on a single image

```bash
python Custom_OCR.py --image images/thyrocare_report.jpg
```

Output CSV will be written to `output/result.csv` by default.

### All options

```bash
python Custom_OCR.py \
  --image   images/thyrocare_report.jpg \   # path to the lab report image
  --out     output/result.csv \             # output CSV path
  --weights model/yolov3_custom.weights \   # trained weights
  --cfg     model/yolov3_custom.cfg \       # YOLOv3 architecture config
  --classes model/classes.names \           # class name file
  --no_annotated                            # skip saving the preview image
```

### What the pipeline does step-by-step

1. Loads the image with OpenCV.
2. Runs YOLOv3 inference via `cv2.dnn` (no PyTorch required at inference time).
3. Applies Non-Maximum Suppression (NMS) to remove duplicate boxes.
4. For each detection: crops → resizes ×3 → grayscale → Gaussian blur → Otsu threshold → `bitwise_not` to get black text on white.
5. Runs each preprocessed crop through `pytesseract` with `--psm 7` (single line mode).
6. Groups OCR results by class (test_name / value / unit / reference_range) and assembles one row per lab test.
7. Writes the result to CSV and saves an annotated preview image.

---

## Training Your Own Model

### Step 1 — Prepare the dataset

```bash
python utils/dataset.py \
  --raw_dir  images/ \
  --out_dir  annotations/ \
  --img_size 416
```

This resizes all images in `images/` to 416×416 (YOLOv3's input size) and creates an empty `.txt` annotation file per image under `annotations/`. You then open each image in a labeling tool and draw bounding boxes for the four classes.

**Recommended labeling tools:** [LabelImg](https://github.com/HumanSignal/labelImg) · [Roboflow](https://roboflow.com/)

YOLO annotation format (one object per line, all values normalized 0–1):
```
<class_id> <x_center> <y_center> <width> <height>
```

Class IDs (as written in `model/classes.names`):
- 0 = test_name
- 1 = value
- 2 = unit
- 3 = reference_range

### Step 2 — Train

```bash
python utils/train_yolo.py \
  --data       annotations/ \
  --classes    model/classes.names \
  --epochs     100 \
  --batch_size 8 \
  --weights    model/yolov3_custom.weights
```

Checkpoints are saved every 10 epochs. Training on a free Colab GPU (T4) takes roughly 1–3 hours for a dataset of 100–500 report images.

> **Note:** `train_yolo.py` imports a `yolov3_arch.py` module that you must provide — it should expose a `YOLOv3(num_classes)` model class and a `yolo_loss(predictions, targets)` function. A ready-made implementation: [ultralytics/yolov3](https://github.com/ultralytics/yolov3).

### Step 3 — Validate

After training, run inference on a held-out set and inspect the annotated preview images saved alongside each output CSV. Adjust `conf_threshold` in `detect.py` if too many or too few regions are detected.

---

## Evaluation

Compare OCR output against manually-verified ground truth:

```bash
python utils/ocr.py \
  --evaluate output/result.csv ground_truth/result_truth.csv
```

Prints per-field exact-match accuracy:

```
Test Name         :  91.3% exact match (42/46)
Unit              :  97.8% exact match (45/46)
Reference Range   :  89.1% exact match (41/46)
Value             :  95.7% exact match (44/46)
```

---

## AWS / Google Colab Deployment

### Google Colab (recommended for training)

- **Free tier:** T4 GPU, 15 GB Drive storage — sufficient for training on a small dataset.
- **Colab Pro/Pro+:** Better GPU allocation and higher RAM (~$10–$50/month).
- Mount Drive to persist weights between sessions (see Setup above).

### AWS SageMaker (recommended for batch production use)

1. Upload `model/`, `images/`, and `output/` to an **S3 bucket**.
2. Launch a SageMaker Notebook instance (ml.t3.medium is sufficient for inference).
3. Add a **lifecycle configuration script** that installs Tesseract at instance startup:

```bash
#!/bin/bash
sudo apt-get update -y
sudo apt-get install -y tesseract-ocr
```

4. For batch processing many reports, wrap `Custom_OCR.py` in a **SageMaker Processing Job** using a custom Docker image that has Tesseract pre-installed — this avoids re-installing on every run.

```dockerfile
FROM python:3.10-slim
RUN apt-get update && apt-get install -y tesseract-ocr libgl1
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . /opt/ml/code
WORKDIR /opt/ml/code
```

---

## Cost Estimate

| Environment | Estimated Cost |
|---|---|
| Google Colab free tier | **$0** (limited GPU quota) |
| Google Colab Pro | ~$10–$50/month |
| Google Drive (storage) | Free up to 15 GB |
| S3 (storage) | Free up to 5 GB/month (free tier) |
| SageMaker ml.t3.medium | ~$0.05/hr (inference only) |
| **Total (light usage)** | **~$0** |

Costs scale with dataset size, training duration, and how often you run SageMaker instances.

---

## Limitations & Known Issues

- **Otsu polarity flip:** On small or text-sparse crops, Otsu's threshold may choose the wrong polarity (white-on-black instead of black-on-white). The pipeline uses a corner-pixel heuristic to detect and correct this, but it can still fail on very noisy scans. Workaround: pre-threshold images manually for problematic inputs.
- **Row alignment:** The assembler assumes detections within each class are ordered top-to-bottom on the page. This is generally true but can break if YOLO detects boxes out of order. Sort by `y1` coordinate per class before passing to `ocr.py` if this happens.
- **Multi-page reports:** The current pipeline processes one image at a time. For multi-page PDFs, convert each page to a separate image first (`pdftoppm`, `pdf2image`) then batch-process.
- **Handwritten or low-resolution scans:** Tesseract performs best at ≥300 DPI. Very low-resolution input scans (phone photos at arm's length) may yield poor OCR accuracy regardless of preprocessing.
- **Provider-specific layouts:** The YOLOv3 model must be trained on reports from the target provider(s). A model trained only on Thyrocare reports may not generalize to SRL, Dr. Lal, or other formats without fine-tuning.

---

*Built by combining YOLOv3 (object detection) and Tesseract (OCR) following the Custom-OCR on AWS project specification. Tested on Thyrocare AAROGYAM C report scans.*
