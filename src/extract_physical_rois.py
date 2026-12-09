from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "data" / "input" / "sample_001"
OUTPUT_ROOT = ROOT / "data" / "output" / "sample_001"
REGISTRATION_DIR = OUTPUT_ROOT / "registration" / "front_panel"
PROJECTED_DIR = REGISTRATION_DIR / "projected_component_masks"

PHYSICAL_PATH = SAMPLE_DIR / "BG_00.png"
HOMOGRAPHY_PATH = REGISTRATION_DIR / "homography.json"
PROJECTED_MANIFEST_PATH = PROJECTED_DIR / "projected_component_manifest.json"
PROJECTED_LABEL_MAP_PATH = PROJECTED_DIR / "projected_stencil_label_map.png"
OUTPUT_DIR = OUTPUT_ROOT / "physical_rois" / "front_panel"

ROI_SIZE = 480
ROI_HALF_SIZE = ROI_SIZE // 2

ROI_ANCHORS = [
    {"name": "top_left", "anchor_stencil": 25, "display_stencils": [7, 25]},
    {"name": "top_right", "anchor_stencil": 24, "display_stencils": [10, 24]},
    {"name": "bottom_right", "anchor_stencil": 22, "display_stencils": [8, 22]},
    {"name": "bottom_left", "anchor_stencil": 26, "display_stencils": [6, 26]},
    {"name": "center", "anchor_stencil": 23, "display_stencils": [9, 23]},
]


def read_image(path: Path, flags: int) -> np.ndarray:
    image = cv2.imread(str(path), flags)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def save_image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write image: {path}")


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in: {path}")
    return value


def resolve_projected_mask(mask_file: str) -> Path:
    normalized = mask_file.replace("\\", "/")
    relative = Path(normalized)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Unsafe projected mask path in manifest: {mask_file}")
    return PROJECTED_DIR / relative


def crop_bounds(
    center_x: float, center_y: float, image_width: int, image_height: int
) -> tuple[int, int, int, int]:
    cx, cy = int(round(center_x)), int(round(center_y))
    x1, y1 = cx - ROI_HALF_SIZE, cy - ROI_HALF_SIZE
    x2, y2 = cx + ROI_HALF_SIZE, cy + ROI_HALF_SIZE
    if x1 < 0 or y1 < 0 or x2 > image_width or y2 > image_height:
        raise ValueError(
            f"The {ROI_SIZE}x{ROI_SIZE} ROI around ({center_x:.1f}, {center_y:.1f}) "
            "would extend outside BG_00.png. Check the homography and projected mask."
        )
    return x1, y1, x2, y2


def largest_component_center(binary_mask: np.ndarray) -> dict[str, Any]:
    binary = (binary_mask > 0).astype(np.uint8)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        raise ValueError("Anchor projected mask contains no foreground component.")
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x = int(stats[largest_label, cv2.CC_STAT_LEFT])
    y = int(stats[largest_label, cv2.CC_STAT_TOP])
    width = int(stats[largest_label, cv2.CC_STAT_WIDTH])
    height = int(stats[largest_label, cv2.CC_STAT_HEIGHT])
    area = int(stats[largest_label, cv2.CC_STAT_AREA])
    total = int(cv2.countNonZero(binary))
    center_x, center_y = centroids[largest_label]
    return {
        "center_xy": [float(center_x), float(center_y)],
        "largest_component_area_px": area,
        "total_mask_area_px": total,
        "largest_component_fraction": float(area / total) if total else 0.0,
        "largest_component_bbox_xywh": [x, y, width, height],
        "connected_component_count": int(count - 1),
    }


def component_color(stencil_value: int) -> tuple[int, int, int]:
    hue = int((stencil_value * 179) / 33) % 180
    hsv = np.uint8([[[hue, 210, 255]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def make_roi_overlay(
    roi: np.ndarray,
    roi_masks: list[tuple[dict[str, Any], np.ndarray]],
    display_stencils: set[int],
) -> np.ndarray:
    overlay = roi.copy()
    color_layer = np.zeros_like(roi)
    draw_mask = np.zeros(roi.shape[:2], dtype=np.uint8)
    labels_to_draw: list[tuple[str, tuple[int, int], tuple[int, int, int]]] = []
    contours_to_draw: list[tuple[list[np.ndarray], tuple[int, int, int]]] = []

    for component, mask_crop in roi_masks:
        stencil = int(component["stencil_value"])
        if stencil not in display_stencils:
            continue
        binary = (mask_crop > 0).astype(np.uint8)
        if cv2.countNonZero(binary) == 0:
            continue
        color = component_color(stencil)
        color_layer[binary > 0] = color
        draw_mask[binary > 0] = 255
        moments = cv2.moments(binary, binaryImage=True)
        if moments["m00"] > 0:
            cx = int(round(moments["m10"] / moments["m00"]))
            cy = int(round(moments["m01"] / moments["m00"]))
            labels_to_draw.append((str(stencil), (cx, cy), color))
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours_to_draw.append((contours, color))

    if np.any(draw_mask):
        blended = cv2.addWeighted(roi, 0.78, color_layer, 0.22, 0)
        overlay[draw_mask > 0] = blended[draw_mask > 0]

    for contours, color in contours_to_draw:
        cv2.drawContours(overlay, contours, -1, color, 2, cv2.LINE_AA)

    for label, (x, y), _color in labels_to_draw:
        cv2.putText(overlay, label, (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(overlay, label, (x, max(18, y - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return overlay


def make_label_visualization(label_crop: np.ndarray, display_stencils: set[int]) -> np.ndarray:
    result = np.zeros((*label_crop.shape, 3), dtype=np.uint8)
    for stencil in display_stencils:
        result[label_crop == stencil] = component_color(stencil)
    return result


def build_contact_sheet(items: list[dict[str, Any]], output_path: Path) -> None:
    cell_width, cell_height, columns = 440, 500, 3
    rows = 2
    sheet = np.full((rows * cell_height, columns * cell_width, 3), 245, dtype=np.uint8)
    for index, item in enumerate(items):
        row, column = divmod(index, columns)
        x0, y0 = column * cell_width, row * cell_height
        image = read_image(Path(item["overlay_path"]), cv2.IMREAD_COLOR)
        resized = cv2.resize(image, (420, 420), interpolation=cv2.INTER_AREA)
        sheet[y0 + 48:y0 + 468, x0 + 10:x0 + 430] = resized
        title = f"{item['assembly_name']} ({item['anchor_xy'][0]}, {item['anchor_xy'][1]})"
        cv2.putText(sheet, title, (x0 + 10, y0 + 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.58, (25, 25, 25), 2, cv2.LINE_AA)
    save_image(output_path, sheet)


def main() -> None:
    required = [PHYSICAL_PATH, HOMOGRAPHY_PATH, PROJECTED_MANIFEST_PATH, PROJECTED_LABEL_MAP_PATH]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required project file is missing:\n{path}\n"
                "Run register_front_panel.py and project_component_masks.py first."
            )

    physical = read_image(PHYSICAL_PATH, cv2.IMREAD_COLOR)
    homography_data = load_json(HOMOGRAPHY_PATH)
    projected_manifest = load_json(PROJECTED_MANIFEST_PATH)
    projected_label_map = read_image(PROJECTED_LABEL_MAP_PATH, cv2.IMREAD_GRAYSCALE)

    image_height, image_width = physical.shape[:2]
    expected_size = homography_data.get("physical_image_size_wh")
    if expected_size and list(expected_size) != [image_width, image_height]:
        raise ValueError(
            f"BG_00.png dimensions {(image_width, image_height)} do not match homography.json {expected_size}."
        )
    if projected_label_map.shape != (image_height, image_width):
        raise ValueError("Projected stencil label map dimensions do not match BG_00.png.")

    components = projected_manifest.get("components")
    if not isinstance(components, list) or not components:
        raise ValueError("projected_component_manifest.json has no component entries.")

    component_by_stencil: dict[int, dict[str, Any]] = {}
    projected_masks: dict[int, np.ndarray] = {}
    all_mask_records: list[tuple[dict[str, Any], np.ndarray]] = []

    for component in components:
        stencil = int(component["stencil_value"])
        component_by_stencil[stencil] = component
        mask_file = component.get("mask_file")
        if not mask_file:
            raise ValueError(f"Stencil {stencil} has no mask_file entry in projected manifest.")
        mask_path = resolve_projected_mask(str(mask_file))
        mask = read_image(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask.shape != (image_height, image_width):
            raise ValueError(f"Projected mask dimensions mismatch: {mask_path}")
        projected_masks[stencil] = mask
        all_mask_records.append((component, mask))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    roi_records: list[dict[str, Any]] = []
    contact_items: list[dict[str, Any]] = []

    for sequence, anchor in enumerate(ROI_ANCHORS, start=1):
        anchor_stencil = int(anchor["anchor_stencil"])
        if anchor_stencil not in component_by_stencil:
            raise ValueError(f"Anchor stencil {anchor_stencil} is missing from projected manifest.")
        if anchor_stencil not in projected_masks:
            raise ValueError(f"Anchor stencil {anchor_stencil} has no projected mask.")

        anchor_component = component_by_stencil[anchor_stencil]
        anchor_stats = largest_component_center(projected_masks[anchor_stencil])
        center_x, center_y = anchor_stats["center_xy"]
        x1, y1, x2, y2 = crop_bounds(center_x, center_y, image_width, image_height)

        roi = physical[y1:y2, x1:x2].copy()
        label_crop = projected_label_map[y1:y2, x1:x2].copy()
        display_stencils = {int(v) for v in anchor["display_stencils"]}

        roi_dir = OUTPUT_DIR / f"assembly_{sequence:02d}_{anchor['name']}"
        roi_dir.mkdir(parents=True, exist_ok=True)
        roi_masks_dir = roi_dir / "projected_component_masks"
        roi_masks_dir.mkdir(parents=True, exist_ok=True)

        roi_mask_items: list[tuple[dict[str, Any], np.ndarray]] = []
        component_intersections: list[dict[str, Any]] = []
        for component, full_mask in all_mask_records:
            stencil = int(component["stencil_value"])
            mask_crop = full_mask[y1:y2, x1:x2]
            roi_mask_items.append((component, mask_crop))
            overlap_pixels = int(cv2.countNonZero(mask_crop))
            if overlap_pixels == 0:
                continue

            full_pixels = int(cv2.countNonZero(full_mask))
            original_mask_name = Path(str(component["mask_file"]).replace("\\", "/")).name
            mask_crop_path = roi_masks_dir / original_mask_name
            save_image(mask_crop_path, mask_crop)
            component_intersections.append({
                "name": component.get("name"),
                "stencil_value": stencil,
                "pixels_in_roi": overlap_pixels,
                "projected_pixels_total": full_pixels,
                "fraction_of_projected_mask_in_roi": round(overlap_pixels / full_pixels, 6) if full_pixels else 0.0,
                "is_displayed_core_component": stencil in display_stencils,
                "interpretation": "Projected CAD mask intersection only; not physical detection evidence.",
            })

        physical_roi_path = roi_dir / "physical_roi.png"
        overlay_path = roi_dir / "component_overlay.png"
        labels_path = roi_dir / "projected_stencil_labels.png"
        components_path = roi_dir / "roi_components.json"

        save_image(physical_roi_path, roi)
        save_image(overlay_path, make_roi_overlay(roi, roi_mask_items, display_stencils))
        save_image(labels_path, make_label_visualization(label_crop, display_stencils))
        components_path.write_text(json.dumps(component_intersections, indent=2), encoding="utf-8")

        roi_record = {
            "assembly_id": f"assembly_{sequence:02d}_{anchor['name']}",
            "anchor_name": anchor["name"],
            "anchor_source": "largest connected component centroid of the projected CAD hex-head mask",
            "anchor_stencil_value": anchor_stencil,
            "anchor_component_name": anchor_component.get("name"),
            "anchor_xy": [round(center_x, 2), round(center_y, 2)],
            "anchor_mask_geometry": anchor_stats,
            "display_stencils": sorted(display_stencils),
            "roi_bounds_xyxy": [x1, y1, x2, y2],
            "roi_size_wh": [x2 - x1, y2 - y1],
            "source_image": str(PHYSICAL_PATH),
            "outputs": {
                "physical_roi": str(physical_roi_path),
                "component_overlay": str(overlay_path),
                "projected_stencil_labels": str(labels_path),
                "projected_component_masks": str(roi_masks_dir),
                "component_intersections": str(components_path),
            },
            "intersecting_projected_components": component_intersections,
            "warning": (
                "The ROI centre comes from the projected CAD mask, not from observing a physical component. "
                "Projected mask intersections do not prove component presence. No status is assigned here."
            ),
        }
        (roi_dir / "roi_manifest.json").write_text(json.dumps(roi_record, indent=2), encoding="utf-8")
        roi_records.append(roi_record)
        contact_items.append({
            "assembly_name": anchor["name"],
            "anchor_xy": [int(round(center_x)), int(round(center_y))],
            "overlay_path": str(overlay_path),
        })

        print(
            f"[ROI_CREATED] {roi_record['assembly_id']} | "
            f"Anchor stencil: {anchor_stencil} | Center: ({center_x:.1f}, {center_y:.1f}) | "
            f"Bounds: ({x1}, {y1})-({x2}, {y2})"
        )

    contact_sheet_path = OUTPUT_DIR / "roi_contact_sheet.png"
    build_contact_sheet(contact_items, contact_sheet_path)
    final_manifest = {
        "project_id": projected_manifest.get("project_id", "sample_001"),
        "source_physical_image": str(PHYSICAL_PATH),
        "source_homography": str(HOMOGRAPHY_PATH),
        "source_projected_component_manifest": str(PROJECTED_MANIFEST_PATH),
        "roi_size_requested_px": ROI_SIZE,
        "roi_count": len(roi_records),
        "roi_strategy": (
            "Five fixed-size crops centred on the largest connected component centroid of the projected CAD "
            "hex-head masks: stencils 25, 24, 22, 26 and 23. No physical fastener clicks are used."
        ),
        "rois": roi_records,
        "scope_note": (
            "This stage extracts physical image regions and records projected CAD mask intersections. "
            "It does not detect or classify physical components and does not assign presence, absence, "
            "displacement, or modification status."
        ),
    }
    manifest_path = OUTPUT_DIR / "roi_manifest.json"
    manifest_path.write_text(json.dumps(final_manifest, indent=2), encoding="utf-8")

    print("\nROI EXTRACTION COMPLETED")
    print("ROIs created:", len(roi_records))
    print("Contact sheet:", contact_sheet_path)
    print("Manifest:", manifest_path)


if __name__ == "__main__":
    main()
