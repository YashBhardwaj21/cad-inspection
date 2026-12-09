from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE = (
    ROOT_DIR
    / "data"
    / "output"
    / "sample_001"
    / "assembly_localization"
    / "capture_001_BG_00"
    / "assembly_roi.png"
)
DEFAULT_OUTPUT_ROOT = (
    ROOT_DIR
    / "data"
    / "output"
    / "sample_001"
    / "physical_detection"
)
DEFAULT_WEIGHTS = "yolov8s-world.pt"

DEFAULT_PROMPTS = [
    "hex-head bolt",
    "metal washer",
    "hex nut",
    "metal screw",
    "metal fastener",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect physical fastener/component candidates with YOLO-World."
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=DEFAULT_IMAGE,
        help="Input image. Defaults to the saved assembly ROI.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory. Defaults under data/output/sample_001/physical_detection/.",
    )
    parser.add_argument(
        "--weights",
        default=DEFAULT_WEIGHTS,
        help="Ultralytics YOLO-World checkpoint. It is downloaded automatically if unavailable.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.05,
        help="Low exploratory confidence threshold; inspect false positives.",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.50,
        help="NMS IoU threshold.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=1280,
        help="Inference image size. Increase for small hardware if memory permits.",
    )
    parser.add_argument(
        "--max-det",
        type=int,
        default=300,
        help="Maximum detections returned by the model.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional Ultralytics device, e.g. 'cpu', '0'. Default: automatic.",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        default=DEFAULT_PROMPTS,
        help="Open-vocabulary text prompts; quote prompts containing spaces.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not 0.0 <= args.conf <= 1.0:
        raise ValueError("--conf must be between 0 and 1.")
    if not 0.0 <= args.iou <= 1.0:
        raise ValueError("--iou must be between 0 and 1.")
    if args.imgsz < 320:
        raise ValueError("--imgsz must be at least 320.")
    if args.max_det < 1:
        raise ValueError("--max-det must be positive.")
    if not args.prompts or any(not p.strip() for p in args.prompts):
        raise ValueError("At least one non-empty prompt is required.")
    if len({p.strip().lower() for p in args.prompts}) != len(args.prompts):
        raise ValueError("Duplicate prompts are not allowed.")


def load_image(path: Path):
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Input image not found: {path}\n"
            "Run assembly localization first or pass --image with a valid image path."
        )
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV could not decode the input image: {path}")
    return path, image


def make_class_color(class_id: int) -> tuple[int, int, int]:
    hue = (class_id * 37 + 7) % 180
    hsv = cv2.cvtColor(
        __import__("numpy").uint8([[[hue, 210, 255]]]),
        cv2.COLOR_HSV2BGR,
    )
    b, g, r = hsv[0, 0]
    return int(b), int(g), int(r)


def extract_detections(result: Any) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return detections

    names = result.names
    for index, box in enumerate(boxes):
        xyxy = box.xyxy[0].detach().cpu().tolist()
        confidence = float(box.conf[0].detach().cpu().item())
        class_id = int(box.cls[0].detach().cpu().item())
        class_name = names.get(class_id, str(class_id)) if isinstance(names, dict) else names[class_id]

        x1, y1, x2, y2 = [float(v) for v in xyxy]
        detections.append(
            {
                "detection_id": f"det_{index + 1:03d}",
                "class_id": class_id,
                "class_name": str(class_name),
                "confidence": round(confidence, 6),
                "bbox_xyxy": [
                    round(x1, 2),
                    round(y1, 2),
                    round(x2, 2),
                    round(y2, 2),
                ],
                "bbox_xywh": [
                    round(x1, 2),
                    round(y1, 2),
                    round(max(0.0, x2 - x1), 2),
                    round(max(0.0, y2 - y1), 2),
                ],
            }
        )
    return detections


def draw_detections(image, detections: list[dict[str, Any]]):
    canvas = image.copy()
    height, width = canvas.shape[:2]
    thickness = max(2, round(min(height, width) / 700))
    font_scale = max(0.45, min(height, width) / 1800)

    for detection in detections:
        x1, y1, x2, y2 = detection["bbox_xyxy"]
        x1 = max(0, min(width - 1, int(round(x1))))
        y1 = max(0, min(height - 1, int(round(y1))))
        x2 = max(0, min(width - 1, int(round(x2))))
        y2 = max(0, min(height - 1, int(round(y2))))
        if x2 <= x1 or y2 <= y1:
            continue

        class_id = detection["class_id"]
        color = make_class_color(class_id)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        label = f"{detection['class_name']} {detection['confidence']:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
        )
        label_y = max(text_h + baseline + 2, y1)
        cv2.rectangle(
            canvas,
            (x1, label_y - text_h - baseline - 4),
            (min(width - 1, x1 + text_w + 6), label_y + 2),
            color,
            thickness=-1,
        )
        cv2.putText(
            canvas,
            label,
            (x1 + 3, label_y - baseline),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    return canvas


def run_detection(args: argparse.Namespace) -> dict[str, Any]:
    image_path, image = load_image(args.image)
    image_height, image_width = image.shape[:2]

    try:
        from ultralytics import YOLOWorld
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics is not installed. Activate your .venv and run:\n"
            "python -m pip install ultralytics"
        ) from exc

    print("\n" + "=" * 65)
    print("PHYSICAL COMPONENT CANDIDATE DETECTION")
    print("=" * 65)
    print(f"Input image : {image_path}")
    print(f"Image size  : {image_width} x {image_height}")
    print(f"Weights     : {args.weights}")
    print(f"Prompts     : {', '.join(args.prompts)}")
    print("Loading YOLO-World model...")

    model = YOLOWorld(args.weights)
    model.set_classes(args.prompts)

    predict_kwargs: dict[str, Any] = {
        "source": str(image_path),
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "max_det": args.max_det,
        "verbose": False,
        "save": False,
    }
    if args.device is not None:
        predict_kwargs["device"] = args.device

    print("Running inference...")
    results = model.predict(**predict_kwargs)
    if not results:
        raise RuntimeError("The model returned no result object.")

    detections = extract_detections(results[0])
    annotated = draw_detections(image, detections)

    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else DEFAULT_OUTPUT_ROOT / "capture_001_BG_00"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    overlay_path = output_dir / "detection_overlay.png"
    detections_path = output_dir / "detections.json"

    if not cv2.imwrite(str(overlay_path), annotated):
        raise IOError(f"Could not save detection overlay: {overlay_path}")

    class_counts: dict[str, int] = {}
    for detection in detections:
        class_name = detection["class_name"]
        class_counts[class_name] = class_counts.get(class_name, 0) + 1

    report = {
        "input_image": str(image_path),
        "input_sha256": sha256_file(image_path),
        "image_dimensions": {
            "width": image_width,
            "height": image_height,
            "channels": int(image.shape[2]),
        },
        "model": {
            "family": "YOLO-World",
            "weights": args.weights,
            "prompts": args.prompts,
            "confidence_threshold": args.conf,
            "iou_threshold": args.iou,
            "image_size": args.imgsz,
            "device": args.device or "automatic",
        },
        "detection_count": len(detections),
        "class_counts": class_counts,
        "interpretation": (
            "Exploratory open-vocabulary detections only. These boxes are not CAD instance matches, "
            "not segmentation masks, and do not establish component presence or absence."
        ),
        "outputs": {
            "annotated_image": str(overlay_path),
            "detections_json": str(detections_path),
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "detections": detections,
    }

    with detections_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, allow_nan=False)

    print("\n" + "-" * 65)
    print("DETECTION SUMMARY")
    print("-" * 65)
    print(f"Candidates found: {len(detections)}")
    if class_counts:
        for class_name, count in sorted(class_counts.items()):
            print(f"  {class_name}: {count}")
    else:
        print("No candidates detected at the selected confidence threshold.")
    print(f"\nAnnotated image: {overlay_path}")
    print(f"Detection JSON : {detections_path}")
    print("\nNOTE: Review every candidate visually. No presence/absence decision is made.")
    print("=" * 65)

    return report


def main() -> int:
    args = parse_args()
    try:
        validate_args(args)
        run_detection(args)
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
