
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = ROOT_DIR / "data" / "input" / "sample_001"
OUTPUT_DIR = (
    ROOT_DIR
    / "data"
    / "output"
    / "sample_001"
    / "capture_quality"
)
OUTPUT_PATH = OUTPUT_DIR / "capture_quality.json"

ANALYSIS_MAX_SIDE = 1280


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resize_for_analysis(image: np.ndarray, max_side: int) -> np.ndarray:
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return image.copy()

    scale = max_side / float(longest)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA,
    )


def analyze_capture(path: Path, capture_id: str) -> dict[str, Any]:
    file_size = path.stat().st_size
    image_hash = sha256_file(path)

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return {
            "capture_id": capture_id,
            "filename": path.name,
            "relative_path": str(path.relative_to(ROOT_DIR)),
            "file_size_bytes": file_size,
            "sha256": image_hash,
            "status": "DECODE_FAILED",
            "error": "OpenCV could not decode this image.",
        }

    height, width = image.shape[:2]
    analysis_image = resize_for_analysis(image, ANALYSIS_MAX_SIDE)
    gray = cv2.cvtColor(analysis_image, cv2.COLOR_BGR2GRAY)

    p5, p50, p95 = np.percentile(gray, [5, 50, 95])
    mean_brightness = float(np.mean(gray))
    contrast_std = float(np.std(gray))

    total_pixels = int(gray.size)
    dark_pixels = int(np.count_nonzero(gray <= 5))
    bright_pixels = int(np.count_nonzero(gray >= 250))

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    laplacian_variance = float(laplacian.var())

    channel_means = np.mean(analysis_image, axis=(0, 1))

    if width > height:
        orientation = "LANDSCAPE"
    elif height > width:
        orientation = "PORTRAIT"
    else:
        orientation = "SQUARE"

    return {
        "capture_id": capture_id,
        "filename": path.name,
        "relative_path": str(path.relative_to(ROOT_DIR)),
        "status": "ANALYZED",
        "file_size_bytes": file_size,
        "sha256": image_hash,
        "image": {
            "width": int(width),
            "height": int(height),
            "channels": int(image.shape[2]),
            "dtype": str(image.dtype),
            "megapixels": round((width * height) / 1_000_000, 3),
            "aspect_ratio_width_height": round(width / height, 6),
            "orientation": orientation,
        },
        "analysis_copy": {
            "width": int(gray.shape[1]),
            "height": int(gray.shape[0]),
            "max_side": ANALYSIS_MAX_SIDE,
        },
        "brightness_and_contrast": {
            "grayscale_mean": round(mean_brightness, 4),
            "grayscale_standard_deviation": round(contrast_std, 4),
            "grayscale_percentile_5": round(float(p5), 4),
            "grayscale_percentile_50": round(float(p50), 4),
            "grayscale_percentile_95": round(float(p95), 4),
            "p95_minus_p5_dynamic_range": round(float(p95 - p5), 4),
            "dark_pixels_le_5_percent": round(100.0 * dark_pixels / total_pixels, 4),
            "bright_pixels_ge_250_percent": round(100.0 * bright_pixels / total_pixels, 4),
            "mean_bgr": [round(float(v), 4) for v in channel_means],
        },
        "sharpness": {
            "laplacian_variance_on_analysis_copy": round(laplacian_variance, 6),
            "interpretation": "Diagnostic sharpness proxy; compare captures cautiously. No universal pass/fail threshold applied.",
        },
    }


def discover_capture_files(project_dir: Path) -> list[Path]:
    src_dir = Path(__file__).resolve().parent
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    try:
        from load_inputs import find_capture_files
    except ImportError as exc:
        raise RuntimeError(
            "Could not import find_capture_files from src/load_inputs.py. "
            "Run this script from the repository with the existing loader present."
        ) from exc

    paths = find_capture_files(project_dir)
    return [Path(p).resolve() for p in paths]


def main() -> None:
    print("\n" + "=" * 68)
    print("PHYSICAL CAPTURE QUALITY ASSESSMENT")
    print("=" * 68)
    print(f"Project: {PROJECT_DIR}")

    if not PROJECT_DIR.is_dir():
        raise FileNotFoundError(f"Project directory not found: {PROJECT_DIR}")

    capture_paths = discover_capture_files(PROJECT_DIR)
    if not capture_paths:
        raise FileNotFoundError(
            "No physical captures found. Expected BG_00.png or images under captures/."
        )

    results = []
    hashes_to_first_capture: dict[str, str] = {}

    for index, path in enumerate(capture_paths, start=1):
        capture_id = f"capture_{index:03d}"
        print(f"\n[{index}/{len(capture_paths)}] {path.name}")

        try:
            result = analyze_capture(path, capture_id)
        except Exception as exc:
            result = {
                "capture_id": capture_id,
                "filename": path.name,
                "relative_path": str(path.relative_to(ROOT_DIR)),
                "status": "ANALYSIS_FAILED",
                "error": f"{type(exc).__name__}: {exc}",
            }

        file_hash = result.get("sha256")
        if file_hash:
            if file_hash in hashes_to_first_capture:
                result["exact_duplicate_of"] = hashes_to_first_capture[file_hash]
            else:
                hashes_to_first_capture[file_hash] = capture_id

        if result["status"] == "ANALYZED":
            image_info = result["image"]
            quality = result["brightness_and_contrast"]
            sharpness = result["sharpness"]
            print(
                f"  Size: {image_info['width']}x{image_info['height']} "
                f"({image_info['megapixels']} MP)"
            )
            print(
                f"  Gray mean/std: "
                f"{quality['grayscale_mean']:.2f}/"
                f"{quality['grayscale_standard_deviation']:.2f}"
            )
            print(
                f"  Dark/bright clipped: "
                f"{quality['dark_pixels_le_5_percent']:.2f}%/"
                f"{quality['bright_pixels_ge_250_percent']:.2f}%"
            )
            print(
                f"  Laplacian variance: "
                f"{sharpness['laplacian_variance_on_analysis_copy']}"
            )
            if result.get("exact_duplicate_of"):
                print(f"  Exact duplicate of: {result['exact_duplicate_of']}")
        else:
            print(f"  {result['status']}: {result.get('error', 'Unknown error')}")

        results.append(result)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    analyzed = sum(item.get("status") == "ANALYZED" for item in results)
    failed = len(results) - analyzed

    report = {
        "project_id": PROJECT_DIR.name,
        "capture_count": len(results),
        "analyzed_count": analyzed,
        "failed_count": failed,
        "metric_notes": [
            "Original capture files are not modified.",
            "Sharpness is reported as Laplacian variance on an analysis copy with maximum side 1280 pixels.",
            "Brightness, contrast and clipping metrics are diagnostic measurements, not automatic pass/fail criteria.",
            "Exact duplicate detection uses SHA-256 and only identifies byte-identical files.",
            "No camera calibration, blur classification, viewpoint classification or assembly detection is performed.",
        ],
        "captures": results,
    }

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, allow_nan=False)

    print("\n" + "=" * 68)
    print("ASSESSMENT SUMMARY")
    print("=" * 68)
    print(f"Captures discovered: {len(results)}")
    print(f"Successfully analyzed: {analyzed}")
    print(f"Failed: {failed}")
    print(f"Report saved: {OUTPUT_PATH}")
    print("No source images were modified.")
    print("=" * 68)


if __name__ == "__main__":
    main()
