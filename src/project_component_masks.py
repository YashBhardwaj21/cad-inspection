from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "data" / "input" / "sample_001"
OUTPUT_ROOT = ROOT / "data" / "output" / "sample_001"
REGISTRATION_DIR = OUTPUT_ROOT / "registration" / "front_panel"

PHYSICAL_PATH = SAMPLE_DIR / "BG_00.png"
MASK_PATH = SAMPLE_DIR / "Mask_00_00.bmp"
HOMOGRAPHY_PATH = REGISTRATION_DIR / "homography.json"
COMPONENT_MANIFEST_PATH = OUTPUT_ROOT / "cad_reference" / "component_manifest.json"
OUTPUT_DIR = REGISTRATION_DIR / "projected_component_masks"

ALPHA = 0.35


def read_image(path: Path, flags: int) -> np.ndarray:
    image = cv2.imread(str(path), flags)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in: {path}")
    return value


def safe_filename(component: dict[str, Any]) -> str:
    original = Path(str(component.get("filename") or "")).name
    if original:
        stem = Path(original).stem
    else:
        name = str(component.get("name") or "component")
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-") or "component"
        stencil = int(component["stencil_value"])
        stem = f"{stencil:03d}_{stem}"
    return f"{stem}.png"


def mask_statistics(binary_mask: np.ndarray) -> dict[str, Any]:
    count = int(cv2.countNonZero(binary_mask))
    if count == 0:
        return {
            "projected_pixel_count": 0,
            "projected_bbox_xywh": None,
            "projected_centroid_xy": None,
        }

    x, y, width, height = cv2.boundingRect(binary_mask)
    moments = cv2.moments(binary_mask, binaryImage=True)
    centroid = [
        round(float(moments["m10"] / moments["m00"]), 2),
        round(float(moments["m01"] / moments["m00"]), 2),
    ]
    return {
        "projected_pixel_count": count,
        "projected_bbox_xywh": [int(x), int(y), int(width), int(height)],
        "projected_centroid_xy": centroid,
    }


def main() -> None:
    for required_path in (PHYSICAL_PATH, MASK_PATH, HOMOGRAPHY_PATH, COMPONENT_MANIFEST_PATH):
        if not required_path.is_file():
            raise FileNotFoundError(
                f"Required project file is missing:\n{required_path}\n"
                "Check the paths above. extract_cad_masks.py writes component_manifest.json "
                "to data/output/sample_001/cad_reference/, while the individual PNG masks "
                "are stored in its component_masks/ subdirectory."
            )

    physical = read_image(PHYSICAL_PATH, cv2.IMREAD_COLOR)
    source_mask = read_image(MASK_PATH, cv2.IMREAD_UNCHANGED)
    homography_data = load_json(HOMOGRAPHY_PATH)
    component_data = load_json(COMPONENT_MANIFEST_PATH)

    if source_mask.ndim == 2:
        channel_index = 0
        stencil_image = source_mask
    elif source_mask.ndim == 3:
        channel_index = int(component_data.get("active_channel_index", 2))
        if channel_index < 0 or channel_index >= source_mask.shape[2]:
            raise ValueError(
                f"Manifest active_channel_index={channel_index} is invalid for "
                f"a {source_mask.shape[2]}-channel mask."
            )
        stencil_image = source_mask[:, :, channel_index]
    else:
        raise ValueError(f"Unsupported mask shape: {source_mask.shape}")

    if stencil_image.dtype != np.uint8:
        raise ValueError(
            f"Expected an 8-bit stencil mask, received {stencil_image.dtype}. "
            "Do not convert the mask to grayscale; preserve its stencil IDs."
        )

    components = component_data.get("components")
    if not isinstance(components, list) or not components:
        raise ValueError("The component manifest has no non-empty 'components' list.")

    H_values = homography_data.get("homography_3x3")
    if H_values is None:
        raise ValueError("homography.json does not contain 'homography_3x3'.")
    H = np.asarray(H_values, dtype=np.float64)
    if H.shape != (3, 3) or not np.isfinite(H).all():
        raise ValueError("The homography must be a finite 3x3 matrix.")

    source_size = homography_data.get("cad_image_size_wh")
    target_size = homography_data.get("physical_image_size_wh")
    if source_size and [stencil_image.shape[1], stencil_image.shape[0]] != list(source_size):
        raise ValueError(
            "The CAD mask dimensions do not match the CAD dimensions recorded in "
            f"homography.json: mask={(stencil_image.shape[1], stencil_image.shape[0])}, "
            f"homography={tuple(source_size)}."
        )
    if target_size and [physical.shape[1], physical.shape[0]] != list(target_size):
        raise ValueError(
            "The physical image dimensions do not match those recorded in "
            f"homography.json: image={(physical.shape[1], physical.shape[0])}, "
            f"homography={tuple(target_size)}."
        )

    stencil_values: list[int] = []
    for component in components:
        if "stencil_value" not in component or "name" not in component:
            raise ValueError("Every component manifest entry needs 'name' and 'stencil_value'.")
        stencil = int(component["stencil_value"])
        if stencil in stencil_values:
            raise ValueError(f"Duplicate stencil value in component manifest: {stencil}")
        if stencil < 0 or stencil > 255:
            raise ValueError(f"Stencil value is outside uint8 range: {stencil}")
        stencil_values.append(stencil)

    source_values = {int(value) for value in np.unique(stencil_image) if int(value) != 0}
    manifest_values = {value for value in stencil_values if value != 0}
    unmapped_values = sorted(source_values - manifest_values)
    if unmapped_values:
        raise ValueError(
            "The CAD mask contains stencil values absent from component_manifest.json: "
            f"{unmapped_values}. Re-run/fix CAD mask extraction before projection."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    masks_dir = OUTPUT_DIR / "individual_masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    target_height, target_width = physical.shape[:2]
    projected_label_map = np.zeros((target_height, target_width), dtype=np.uint8)
    projected_components: list[dict[str, Any]] = []
    color_layer = np.zeros_like(physical)
    seen_filenames: set[str] = set()
    source_pixel_mismatches: list[str] = []

    for component in components:
        name = str(component["name"])
        stencil = int(component["stencil_value"])
        filename = safe_filename(component)
        if filename in seen_filenames:
            raise ValueError(f"Duplicate output filename generated for component: {filename}")
        seen_filenames.add(filename)

        source_binary = (stencil_image == stencil).astype(np.uint8)
        source_pixel_count = int(cv2.countNonZero(source_binary))
        manifest_pixel_count = component.get("pixel_count")
        if manifest_pixel_count is not None and int(manifest_pixel_count) != source_pixel_count:
            source_pixel_mismatches.append(
                f"{name} (stencil {stencil}: manifest={manifest_pixel_count}, "
                f"actual={source_pixel_count})"
            )

        projected_binary = cv2.warpPerspective(
            source_binary,
            H,
            (target_width, target_height),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        projected_binary = (projected_binary > 0).astype(np.uint8) * 255

        output_mask_path = masks_dir / filename
        if not cv2.imwrite(str(output_mask_path), projected_binary):
            raise OSError(f"Could not write projected component mask: {output_mask_path}")

        projected_label_map[projected_binary > 0] = stencil

        color = component.get("color_bgr", [0, 255, 255])
        if not isinstance(color, list) or len(color) != 3:
            color = [0, 255, 255]
        color_bgr = tuple(int(np.clip(value, 0, 255)) for value in color)
        color_layer[projected_binary > 0] = color_bgr

        stats = mask_statistics(projected_binary)
        projected_components.append(
            {
                "name": name,
                "stencil_value": stencil,
                "source_status": component.get("status"),
                "source_pixel_count": source_pixel_count,
                "manifest_source_pixel_count": manifest_pixel_count,
                "mask_file": str(Path("individual_masks") / filename),
                **stats,
                "projection_note": (
                    "No source pixels for this stencil value."
                    if source_pixel_count == 0
                    else "Projected using the front-panel homography; verify surface applicability."
                ),
            }
        )

    overlay = physical.copy()
    projected_area = projected_label_map > 0
    if np.any(projected_area):
        blended = cv2.addWeighted(physical, 1.0 - ALPHA, color_layer, ALPHA, 0)
        overlay[projected_area] = blended[projected_area]

    for item in projected_components:
        centroid = item["projected_centroid_xy"]
        if centroid is None:
            continue
        x, y = int(round(centroid[0])), int(round(centroid[1]))
        label = str(item["stencil_value"])
        cv2.putText(overlay, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(overlay, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (255, 255, 255), 2, cv2.LINE_AA)

    overlay_path = OUTPUT_DIR / "projected_components_overlay.png"
    label_map_path = OUTPUT_DIR / "projected_stencil_label_map.png"
    manifest_path = OUTPUT_DIR / "projected_component_manifest.json"

    if not cv2.imwrite(str(overlay_path), overlay):
        raise OSError(f"Could not write overlay: {overlay_path}")
    if not cv2.imwrite(str(label_map_path), projected_label_map):
        raise OSError(f"Could not write label map: {label_map_path}")

    validation_errors = homography_data.get("validation_errors_px", [])
    validation_mean = homography_data.get("validation_mean_error_px")
    validation_max = homography_data.get("validation_max_error_px")
    if validation_errors:
        validation_warning = (
            "The saved registration includes independent hold-out point errors. "
            "Review the overlay and validation errors before using projected positions for decisions."
        )
    elif homography_data.get("validation_status") == "VISUAL_REVIEW_REQUIRED_NO_INDEPENDENT_HOLDOUT":
        validation_warning = (
            "This registration was estimated from four front-panel corners and has no independent "
            "numeric hold-out check. Visually inspect the complete front-panel boundary overlay."
        )
    else:
        validation_warning = None

    report = {
        "project_id": component_data.get("project_id", "sample_001"),
        "source_mask": str(MASK_PATH),
        "source_physical_image": str(PHYSICAL_PATH),
        "source_homography": str(HOMOGRAPHY_PATH),
        "homography_direction": homography_data.get("direction"),
        "active_mask_channel_index": channel_index,
        "target_image_size_wh": [int(target_width), int(target_height)],
        "component_count": len(projected_components),
        "components_with_source_pixels": sum(x["source_pixel_count"] > 0 for x in projected_components),
        "components_without_source_pixels": sum(x["source_pixel_count"] == 0 for x in projected_components),
        "components_with_projected_pixels": sum(x["projected_pixel_count"] > 0 for x in projected_components),
        "components_without_projected_pixels": sum(x["projected_pixel_count"] == 0 for x in projected_components),
        "homography_validation_errors_px": validation_errors,
        "homography_validation_mean_error_px": validation_mean,
        "homography_validation_max_error_px": validation_max,
        "source_pixel_count_mismatches": source_pixel_mismatches,
        "unmapped_source_stencil_values": unmapped_values,
        "registration_scope_warning": (
            "This homography was estimated from landmarks on the front-facing panel. "
            "A single homography is not valid for the top, rear, or side planes, nor does "
            "it correct depth differences. Projected masks for components outside the "
            "front panel are candidate locations only and must not be treated as validated."
        ),
        "registration_validation_warning": validation_warning,
        "registration_validation_status": homography_data.get("validation_status"),
        "outputs": {
            "individual_masks_directory": str(masks_dir),
            "overlay": str(overlay_path),
            "stencil_label_map": str(label_map_path),
        },
        "components": projected_components,
    }
    manifest_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nProjected component masks created:", masks_dir)
    print("Components in manifest:", len(projected_components))
    print("Components with source pixels:", report["components_with_source_pixels"])
    print("Components without source pixels:", report["components_without_source_pixels"])
    print("Overlay:", overlay_path)
    print("Label map:", label_map_path)
    print("Component manifest:", manifest_path)

    if source_pixel_mismatches:
        print("\nWARNING: source pixel counts differ from component_manifest.json:")
        for mismatch in source_pixel_mismatches:
            print(" -", mismatch)
    if validation_errors:
        print("\nRegistration hold-out errors (px):", validation_errors)
        print("Mean / max error (px):", validation_mean, "/", validation_max)
    print(
        "\nIMPORTANT: these projections use a front-panel homography. "
        "Do not interpret top/rear/side component projections as geometrically validated."
    )


if __name__ == "__main__":
    main()
