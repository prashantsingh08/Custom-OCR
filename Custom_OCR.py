"""
Custom_OCR.py
-------------
Main entry point. Matches the "Getting Started" usage from the project spec:

    python Custom_OCR.py --image <yourimage.jpg>

Full pipeline:
    1. Load image.
    2. Detect bounding boxes with the custom-trained YOLOv3 model.
    3. Crop each detected region.
    4. Preprocess (resize 3x -> grayscale -> blur -> Otsu threshold -> bitwise_not).
    5. Run each region through Tesseract OCR.
    6. Assemble + save the result as a CSV.
"""

import argparse
import sys
from pathlib import Path

import cv2

from utils.detect import YoloDetector, draw_boxes
from utils.preprocess import preprocess_batch
from utils.ocr import assemble_rows, write_csv


def run_pipeline(
    image_path: str,
    out_path: str,
    weights: str = "model/yolov3_custom.weights",
    cfg: str = "model/yolov3_custom.cfg",
    classes: str = "model/classes.names",
    save_annotated: bool = True,
) -> None:
    image_path = Path(image_path)
    if not image_path.exists():
        sys.exit(f"Image not found: {image_path}")

    image = cv2.imread(str(image_path))
    if image is None:
        sys.exit(f"Could not read image: {image_path}")

    print(f"[1/5] Loaded image {image_path.name} ({image.shape[1]}x{image.shape[0]})")

    weights_path = Path(weights)
    classes_path = Path(classes)
    cfg_path = Path(cfg)

    if not weights_path.exists():
        sys.exit(
            f"Missing required model file: {weights_path}\n"
            f"Train a model first with utils/train_yolo.py, or place a pretrained model checkpoint under model/."
        )
    if not classes_path.exists():
        sys.exit(
            f"Missing required class label file: {classes_path}\n"
            f"Create model/classes.names with one class label per line."
        )
    if cfg_path.exists():
        cfg_arg = str(cfg_path)
    else:
        cfg_arg = None
        print(f"Warning: Darknet cfg not found: {cfg_path}. Using PyTorch checkpoint inference.")

    detector = YoloDetector(weights_path=str(weights_path), cfg_path=cfg_arg, classes_path=str(classes_path))
    boxes = detector.detect(image)
    print(f"[2/5] Detected {len(boxes)} regions")

    if not boxes:
        sys.exit("No regions detected — check model weights/confidence threshold.")

    if save_annotated:
        annotated = draw_boxes(image, boxes, detector)
        annotated_path = Path(out_path).parent / f"{image_path.stem}_annotated.jpg"
        annotated_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(annotated_path), annotated)
        print(f"      Saved annotated preview to {annotated_path}")

    print("[3/5] Cropping + preprocessing regions "
          "(resize 3x -> grayscale -> blur -> Otsu threshold -> bitwise_not)")
    preprocessed = preprocess_batch(image, boxes)

    print("[4/5] Running Tesseract OCR on each region")
    rows = assemble_rows(preprocessed, detector)

    print(f"[5/5] Writing {len(rows)} rows to {out_path}")
    write_csv(rows, out_path)

    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Custom YOLOv3 + Tesseract OCR pipeline for lab reports"
    )
    parser.add_argument("--image", required=True, help="Path to the lab report image")
    parser.add_argument("--out", default="output/result.csv", help="Path to write the output CSV")
    parser.add_argument("--weights", default="model/yolov3_custom.weights")
    parser.add_argument("--cfg", default="model/yolov3_custom.cfg")
    parser.add_argument("--classes", default="model/classes.names")
    parser.add_argument(
        "--no_annotated", action="store_true",
        help="Skip saving the bounding-box-annotated preview image"
    )
    args = parser.parse_args()

    run_pipeline(
        image_path=args.image,
        out_path=args.out,
        weights=args.weights,
        cfg=args.cfg,
        classes=args.classes,
        save_annotated=not args.no_annotated,
    )
