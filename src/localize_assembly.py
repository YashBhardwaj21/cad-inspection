
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PROJECT_DIR = ROOT_DIR / "data" / "input" / "sample_001"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "data" / "output" / "sample_001" / "assembly_localization"

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

DEFAULT_AUTO_RECT = (0.30, 0.02, 0.52, 0.80)

DEFAULT_MAX_SIDE = 1280
DEFAULT_GRABCUT_ITERATIONS = 5
DEFAULT_ROI_PADDING_FRACTION = 0.025


def safe_stem(filename: str) -> str:
    stem = Path(filename).stem
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return cleaned or "capture"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_capture_files(project_dir: Path) -> list[Path]:
    if not project_dir.is_dir():
        raise FileNotFoundError(f"Project directory not found: {project_dir}")

    candidates: list[Path] = []
    primary = project_dir / "BG_00.png"
    if primary.is_file():
        candidates.append(primary)

    captures_dir = project_dir / "captures"
    if captures_dir.is_dir():
        candidates.extend(
            path
            for path in captures_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )

    unique = {path.resolve() for path in candidates}
    return sorted(unique, key=lambda path: str(path).lower())


def load_capture(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV could not decode image: {path}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected a 3-channel BGR image: {path}; got {image.shape}")
    return image


def make_analysis_copy(image: np.ndarray, max_side: int) -> tuple[np.ndarray, float, float]:
    height, width = image.shape[:2]
    scale = min(1.0, max_side / float(max(height, width)))
    analysis_width = max(1, int(round(width * scale)))
    analysis_height = max(1, int(round(height * scale)))
    if (analysis_width, analysis_height) == (width, height):
        analysis = image.copy()
    else:
        analysis = cv2.resize(
            image,
            (analysis_width, analysis_height),
            interpolation=cv2.INTER_AREA,
        )
    return analysis, analysis_width / width, analysis_height / height


def normalized_rect_to_pixels(
    normalized_rect: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    nx, ny, nw, nh = normalized_rect
    if not (0 < nw <= 1 and 0 < nh <= 1 and 0 <= nx < 1 and 0 <= ny < 1):
        raise ValueError(f"Invalid normalized initialization rectangle: {normalized_rect}")
    x = int(round(nx * width))
    y = int(round(ny * height))
    rect_width = int(round(nw * width))
    rect_height = int(round(nh * height))
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    rect_width = max(1, min(rect_width, width - x))
    rect_height = max(1, min(rect_height, height - y))
    return x, y, rect_width, rect_height


def select_manual_rectangle(analysis_image: np.ndarray, filename: str) -> tuple[int, int, int, int]:
    preview = analysis_image.copy()
    cv2.putText(
        preview,
        "Select a rectangle around the COMPLETE assembly; ENTER to accept, ESC to cancel",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    window_name = f"Assembly ROI selection - {filename}"
    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, min(1200, preview.shape[1]), min(900, preview.shape[0]))
        rect = cv2.selectROI(window_name, preview, showCrosshair=True, fromCenter=False)
    except cv2.error as exc:
        raise RuntimeError(
            "Manual ROI selection requires a desktop OpenCV GUI. "
            "Run without --manual or use a GUI-enabled Python environment."
        ) from exc
    finally:
        cv2.destroyAllWindows()

    x, y, width, height = map(int, rect)
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Manual ROI selection cancelled for {filename}.")
    return x, y, width, height


def run_grabcut(
    analysis_image: np.ndarray,
    rect: tuple[int, int, int, int],
    iterations: int,
) -> np.ndarray:
    height, width = analysis_image.shape[:2]
    x, y, rect_width, rect_height = rect

    if rect_width < 2 or rect_height < 2:
        raise ValueError("GrabCut initialization rectangle is too small.")
    if x < 0 or y < 0 or x + rect_width > width or y + rect_height > height:
        raise ValueError("GrabCut initialization rectangle exceeds image bounds.")

    mask = np.zeros((height, width), dtype=np.uint8)
    background_model = np.zeros((1, 65), dtype=np.float64)
    foreground_model = np.zeros((1, 65), dtype=np.float64)

    try:
        cv2.grabCut(
            analysis_image,
            mask,
            rect,
            background_model,
            foreground_model,
            iterations,
            cv2.GC_INIT_WITH_RECT,
        )
    except cv2.error as exc:
        raise RuntimeError(f"GrabCut failed: {exc}") from exc

    foreground = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
        255,
        0,
    ).astype(np.uint8)
    return foreground


def largest_connected_component(binary_mask: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        (binary_mask > 0).astype(np.uint8),
        connectivity=8,
        ltype=cv2.CV_32S,
    )

    if count <= 1:
        raise RuntimeError("GrabCut did not produce a foreground component.")

    foreground_ids = np.arange(1, count)
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_offset = int(np.argmax(areas))
    largest_label = int(foreground_ids[largest_offset])

    component = np.where(labels == largest_label, 255, 0).astype(np.uint8)
    x, y, width, height, area = map(int, stats[largest_label])
    total_foreground_pixels = int(np.count_nonzero(binary_mask))

    diagnostics = {
        "connected_foreground_components": int(count - 1),
        "largest_component_area_analysis_pixels": area,
        "total_foreground_area_analysis_pixels": total_foreground_pixels,
        "largest_component_fraction_of_grabcut_foreground": round(
            area / total_foreground_pixels, 6
        ) if total_foreground_pixels else None,
        "largest_component_bbox_analysis_xywh": [x, y, width, height],
    }
    return component, diagnostics


def scale_bbox_to_original(
    bbox: tuple[int, int, int, int],
    scale_x: float,
    scale_y: float,
    original_width: int,
    original_height: int,
) -> tuple[int, int, int, int]:
    x, y, width, height = bbox
    x0 = int(np.floor(x / scale_x))
    y0 = int(np.floor(y / scale_y))
    x1 = int(np.ceil((x + width) / scale_x))
    y1 = int(np.ceil((y + height) / scale_y))

    x0 = max(0, min(x0, original_width - 1))
    y0 = max(0, min(y0, original_height - 1))
    x1 = max(x0 + 1, min(x1, original_width))
    y1 = max(y0 + 1, min(y1, original_height))
    return x0, y0, x1 - x0, y1 - y0


def add_padding(
    bbox: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
    padding_fraction: float,
) -> tuple[int, int, int, int]:
    x, y, width, height = bbox
    pad_x = int(round(width * padding_fraction))
    pad_y = int(round(height * padding_fraction))

    x0 = max(0, x - pad_x)
    y0 = max(0, y - pad_y)
    x1 = min(image_width, x + width + pad_x)
    y1 = min(image_height, y + height + pad_y)
    return x0, y0, x1 - x0, y1 - y0


def make_overlay(
    original: np.ndarray,
    full_resolution_mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    roi_bbox: tuple[int, int, int, int],
) -> np.ndarray:
    overlay = original.copy()
    tint = np.zeros_like(original)
    tint[:, :, 1] = 255
    foreground = full_resolution_mask > 0
    tinted = cv2.addWeighted(original, 0.72, tint, 0.28, 0)
    overlay[foreground] = tinted[foreground]

    x, y, width, height = bbox
    rx, ry, rwidth, rheight = roi_bbox

    cv2.rectangle(overlay, (x, y), (x + width - 1, y + height - 1), (0, 220, 0), 5)
    cv2.rectangle(
        overlay,
        (rx, ry),
        (rx + rwidth - 1, ry + rheight - 1),
        (0, 0, 255),
        5,
    )

    cv2.putText(
        overlay,
        "GREEN: GrabCut foreground extent | RED: saved ROI crop",
        (25, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return overlay


def process_capture(
    image_path: Path,
    capture_id: str,
    output_dir: Path,
    max_side: int,
    iterations: int,
    manual: bool,
) -> dict[str, Any]:
    original = load_capture(image_path)
    original_height, original_width = original.shape[:2]

    analysis_image, scale_x, scale_y = make_analysis_copy(original, max_side)
    analysis_height, analysis_width = analysis_image.shape[:2]

    if manual:
        init_rect = select_manual_rectangle(analysis_image, image_path.name)
        method = "manual_rectangle_grabcut"
    else:
        init_rect = normalized_rect_to_pixels(
            DEFAULT_AUTO_RECT,
            analysis_width,
            analysis_height,
        )
        method = "grabcut_with_sample_initialization_rectangle"

    raw_foreground = run_grabcut(
        analysis_image,
        init_rect,
        iterations,
    )

    main_component_mask, component_diagnostics = largest_connected_component(
        raw_foreground
    )

    foreground_bbox_analysis = tuple(
        component_diagnostics["largest_component_bbox_analysis_xywh"]
    )
    foreground_bbox_original = scale_bbox_to_original(
        foreground_bbox_analysis,
        scale_x,
        scale_y,
        original_width,
        original_height,
    )

    roi_bbox = add_padding(
        foreground_bbox_original,
        original_width,
        original_height,
        DEFAULT_ROI_PADDING_FRACTION,
    )

    full_resolution_mask = cv2.resize(
        main_component_mask,
        (original_width, original_height),
        interpolation=cv2.INTER_NEAREST,
    )

    x, y, width, height = roi_bbox
    roi_image = original[y:y + height, x:x + width].copy()
    roi_mask = full_resolution_mask[y:y + height, x:x + width].copy()

    overlay = make_overlay(
        original,
        full_resolution_mask,
        foreground_bbox_original,
        roi_bbox,
    )

    fx, fy, fw, fh = foreground_bbox_analysis
    foreground_fraction = float(
        component_diagnostics["largest_component_area_analysis_pixels"]
        / (analysis_width * analysis_height)
    )
    bbox_fraction = float((fw * fh) / (analysis_width * analysis_height))
    bbox_aspect_ratio = float(fw / fh) if fh else None

    init_x, init_y, init_w, init_h = init_rect
    distances_to_init_edges = {
        "left": int(fx - init_x),
        "top": int(fy - init_y),
        "right": int((init_x + init_w) - (fx + fw)),
        "bottom": int((init_y + init_h) - (fy + fh)),
    }

    warnings: list[str] = []
    if component_diagnostics["connected_foreground_components"] > 1:
        warnings.append(
            "GrabCut produced multiple foreground components; only the largest was used for ROI estimation."
        )
    if component_diagnostics["largest_component_fraction_of_grabcut_foreground"] < 0.90:
        warnings.append(
            "The largest foreground component contains less than 90% of GrabCut foreground pixels."
        )
    if bbox_fraction > 0.80:
        warnings.append(
            "The estimated foreground bounding box occupies more than 80% of the analysis image."
        )
    if foreground_fraction < 0.02:
        warnings.append(
            "The estimated foreground occupies less than 2% of the analysis image."
        )
    boundary_margin = max(5, int(round(0.01 * min(analysis_width, analysis_height))))
    if min(distances_to_init_edges.values()) <= boundary_margin:
        warnings.append(
            "The foreground extent is close to the initialization rectangle boundary; check for clipping or segmentation leakage."
        )

    status = "CANDIDATE_REVIEW_REQUIRED"
    if manual:
        status = "MANUAL_INITIALIZATION_REVIEW_REQUIRED"

    capture_output_dir = output_dir / f"{capture_id}_{safe_stem(image_path.name)}"
    capture_output_dir.mkdir(parents=True, exist_ok=True)

    outputs = {
        "assembly_roi": capture_output_dir / "assembly_roi.png",
        "assembly_mask": capture_output_dir / "assembly_mask.png",
        "roi_mask": capture_output_dir / "roi_mask.png",
        "localization_overlay": capture_output_dir / "localization_overlay.png",
        "analysis_preview": capture_output_dir / "analysis_preview.png",
    }

    write_results = {
        "assembly_roi": cv2.imwrite(str(outputs["assembly_roi"]), roi_image),
        "assembly_mask": cv2.imwrite(str(outputs["assembly_mask"]), full_resolution_mask),
        "roi_mask": cv2.imwrite(str(outputs["roi_mask"]), roi_mask),
        "localization_overlay": cv2.imwrite(str(outputs["localization_overlay"]), overlay),
    }

    analysis_overlay = make_overlay(
        analysis_image,
        main_component_mask,
        foreground_bbox_analysis,
        init_rect,
    )
    write_results["analysis_preview"] = cv2.imwrite(
        str(outputs["analysis_preview"]),
        analysis_overlay,
    )

    failed_writes = [name for name, ok in write_results.items() if not ok]
    if failed_writes:
        raise IOError(f"Failed to write localization outputs: {failed_writes}")

    rx, ry, rw, rh = roi_bbox
    report: dict[str, Any] = {
        "capture_id": capture_id,
        "source_filename": image_path.name,
        "source_relative_path": str(image_path),
        "source_sha256": sha256_file(image_path),
        "method": method,
        "status": status,
        "review_required": True,
        "original_image": {
            "width": original_width,
            "height": original_height,
            "channels": int(original.shape[2]),
        },
        "analysis_image": {
            "width": analysis_width,
            "height": analysis_height,
            "scale_x": round(scale_x, 8),
            "scale_y": round(scale_y, 8),
        },
        "grabcut": {
            "iterations": iterations,
            "initialization_rectangle_analysis_xywh": list(init_rect),
            "initialization_rectangle_normalized_xywh": [
                round(init_rect[0] / analysis_width, 6),
                round(init_rect[1] / analysis_height, 6),
                round(init_rect[2] / analysis_width, 6),
                round(init_rect[3] / analysis_height, 6),
            ],
            **component_diagnostics,
        },
        "localization": {
            "foreground_bbox_original_xywh": list(foreground_bbox_original),
            "padded_roi_bbox_original_xywh": list(roi_bbox),
            "foreground_area_fraction_analysis": round(foreground_fraction, 6),
            "foreground_bbox_fraction_analysis": round(bbox_fraction, 6),
            "foreground_bbox_aspect_ratio": round(bbox_aspect_ratio, 6) if bbox_aspect_ratio else None,
            "distance_from_foreground_bbox_to_initial_rect_edges_analysis_pixels": distances_to_init_edges,
        },
        "warnings": warnings,
        "outputs": {
            name: str(path.relative_to(ROOT_DIR)) if path.is_relative_to(ROOT_DIR) else str(path)
            for name, path in outputs.items()
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    report_path = capture_output_dir / "localization_report.json"
    with report_path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=4, allow_nan=False)

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate reviewable assembly ROI candidates for project captures."
    )
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=DEFAULT_PROJECT_DIR,
        help="Project input directory (default: data/input/sample_001).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for localization artifacts.",
    )
    parser.add_argument(
        "--max-side",
        type=int,
        default=DEFAULT_MAX_SIDE,
        help="Maximum analysis image side in pixels (default: 1280).",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=DEFAULT_GRABCUT_ITERATIONS,
        help="GrabCut iterations (default: 5).",
    )
    parser.add_argument(
        "--manual",
        action="store_true",
        help="Select an approximate assembly rectangle for every capture interactively.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    project_dir = args.project_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if args.max_side < 256:
        print("ERROR: --max-side must be at least 256.", file=sys.stderr)
        return 2
    if args.iterations < 1 or args.iterations > 20:
        print("ERROR: --iterations must be between 1 and 20.", file=sys.stderr)
        return 2

    try:
        capture_paths = discover_capture_files(project_dir)
        if not capture_paths:
            raise FileNotFoundError(
                "No captures found. Put BG_00.png in the project root or add images under captures/."
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        summary: dict[str, Any] = {
            "project_id": project_dir.name,
            "capture_count": len(capture_paths),
            "processed_count": 0,
            "failed_count": 0,
            "method": "OpenCV GrabCut; candidate outputs require visual review",
            "notes": [
                "The source capture files are never modified.",
                "The segmentation is computed on a resized analysis copy and expanded with nearest-neighbour interpolation for diagnostics.",
                "The ROI is a padded crop around the largest GrabCut foreground component.",
                "Automatic initialization is tuned for the supplied sample_001 front-view capture; other viewpoints may need --manual.",
                "No model confidence is reported. The output is a candidate localization, not a validated detector result.",
                "The localization mask is not suitable for dimensional metrology or final component segmentation.",
            ],
            "captures": [],
        }

        print("\n" + "=" * 65)
        print("ASSEMBLY LOCALIZATION")
        print("=" * 65)
        print(f"Project: {project_dir.name}")
        print(f"Captures found: {len(capture_paths)}")
        print(f"Mode: {'MANUAL INITIALIZATION' if args.manual else 'AUTO INITIALIZATION'}")

        for index, image_path in enumerate(capture_paths, start=1):
            capture_id = f"capture_{index:03d}"
            print(f"\n[{index}/{len(capture_paths)}] {image_path.name}")
            try:
                report = process_capture(
                    image_path=image_path,
                    capture_id=capture_id,
                    output_dir=output_dir,
                    max_side=args.max_side,
                    iterations=args.iterations,
                    manual=args.manual,
                )
                summary["captures"].append(report)
                summary["processed_count"] += 1

                print(
                    "Foreground bbox (original xywh):",
                    report["localization"]["foreground_bbox_original_xywh"],
                )
                print(
                    "Saved ROI bbox (original xywh):",
                    report["localization"]["padded_roi_bbox_original_xywh"],
                )
                print(
                    "Largest component fraction:",
                    report["grabcut"]["largest_component_fraction_of_grabcut_foreground"],
                )
                print("Status:", report["status"])
                for warning in report["warnings"]:
                    print("WARNING:", warning)

            except Exception as exc:
                summary["failed_count"] += 1
                failure = {
                    "capture_id": capture_id,
                    "source_filename": image_path.name,
                    "status": "FAILED",
                    "error": str(exc),
                }
                summary["captures"].append(failure)
                print("FAILED:", exc)

        summary_path = output_dir / "localization_summary.json"
        with summary_path.open("w", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=4, allow_nan=False)

        print("\n" + "=" * 65)
        print("LOCALIZATION SUMMARY")
        print("=" * 65)
        print("Captures found:", summary["capture_count"])
        print("Processed:", summary["processed_count"])
        print("Failed:", summary["failed_count"])
        print("Summary:", summary_path)
        print("\nAll successful results are candidates and require visual review.")
        print("=" * 65)

        return 0 if summary["failed_count"] == 0 else 1

    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
