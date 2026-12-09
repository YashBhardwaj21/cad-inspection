
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
PROJECT_ID = "sample_001"

CAD_REFERENCE_DIR = (
    ROOT_DIR / "data" / "output" / PROJECT_ID / "cad_reference"
)
MASKS_DIR = CAD_REFERENCE_DIR / "component_masks"
MANIFEST_PATH = CAD_REFERENCE_DIR / "component_manifest.json"
OUTPUT_PATH = CAD_REFERENCE_DIR / "component_geometry.json"

CONNECTIVITY = 8

MIN_PIXELS_FOR_SHAPE_DESCRIPTORS = 10


def load_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Component manifest not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    if not isinstance(manifest, dict):
        raise ValueError("Manifest root must be a JSON object.")
    if not isinstance(manifest.get("components"), list):
        raise ValueError("Manifest must contain a 'components' list.")
    if not manifest["components"]:
        raise ValueError("Manifest contains no component records.")

    return manifest


def expected_2d_shape(manifest: dict[str, Any]) -> tuple[int, int] | None:
    shape = manifest.get("mask_shape")
    if shape is None:
        return None
    if not isinstance(shape, list) or len(shape) < 2:
        raise ValueError(f"Invalid mask_shape in manifest: {shape}")
    return int(shape[0]), int(shape[1])


def load_binary_mask(
    path: Path,
    expected_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Component mask not found: {path}")

    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise ValueError(f"Could not decode component mask: {path}")
    if mask.ndim != 2:
        raise ValueError(
            f"Expected a single-channel component mask: {path}; "
            f"received shape {mask.shape}."
        )

    unique_values = set(int(v) for v in np.unique(mask))
    if not unique_values.issubset({0, 255}):
        raise ValueError(
            f"Mask is not binary (expected only 0 and 255): {path}; "
            f"found values {sorted(unique_values)}."
        )

    if expected_shape is not None and mask.shape != expected_shape:
        raise ValueError(
            f"Component mask dimensions do not match source mask: {path}; "
            f"expected {expected_shape}, got {mask.shape}."
        )

    return (mask == 255).astype(np.uint8)


def validate_component_records(components: list[dict[str, Any]]) -> None:
    filenames: set[str] = set()
    identities: set[tuple[str, int]] = set()

    for index, component in enumerate(components):
        if not isinstance(component, dict):
            raise ValueError(f"Component entry {index} is not a JSON object.")

        name = component.get("name")
        filename = component.get("filename")
        stencil = component.get("stencil_value")

        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Component entry {index} has an invalid name.")
        if not isinstance(filename, str) or not filename.strip():
            raise ValueError(f"Component '{name}' has no mask filename.")
        if Path(filename).name != filename or Path(filename).is_absolute():
            raise ValueError(
                f"Unsafe component mask filename for '{name}': {filename}"
            )
        if isinstance(stencil, bool) or not isinstance(stencil, int):
            raise ValueError(f"Component '{name}' has an invalid stencil value.")

        if filename in filenames:
            raise ValueError(f"Duplicate component mask filename: {filename}")
        filenames.add(filename)

        mask_name = str(component.get("mask_name", ""))
        identity = (mask_name, stencil)
        if identity in identities:
            raise ValueError(
                f"Duplicate stencil identity {identity} in component manifest."
            )
        identities.add(identity)


def contour_depths(hierarchy: np.ndarray) -> list[int]:
    depths: list[int] = []
    for contour_index in range(len(hierarchy)):
        depth = 0
        parent = int(hierarchy[contour_index][3])
        while parent != -1:
            depth += 1
            parent = int(hierarchy[parent][3])
        depths.append(depth)
    return depths


def measure_contour_descriptors(
    region_crop: np.ndarray,
    pixel_area: int,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "contour_count": 0,
        "hole_count": 0,
        "contour_area_px2": None,
        "convex_hull_area_px2": None,
        "outer_perimeter_px": None,
        "total_perimeter_px": None,
        "solidity": None,
        "circularity": None,
        "descriptor_quality": None,
        "descriptor_notes": [],
    }

    contours, hierarchy_array = cv2.findContours(
        region_crop.copy(),
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    result["contour_count"] = len(contours)

    if not contours or hierarchy_array is None:
        result["descriptor_quality"] = "DEGENERATE"
        result["descriptor_notes"].append("NO_CONTOURS")
        return result

    hierarchy = hierarchy_array[0]
    depths = contour_depths(hierarchy)

    net_contour_area = 0.0
    for index, contour in enumerate(contours):
        area = float(cv2.contourArea(contour))
        net_contour_area += area if depths[index] % 2 == 0 else -area

    net_contour_area = max(0.0, net_contour_area)

    external_contours = [
        contours[i] for i, depth in enumerate(depths) if depth == 0
    ]
    hole_count = sum(1 for depth in depths if depth % 2 == 1)

    total_perimeter = float(
        sum(cv2.arcLength(contour, True) for contour in contours)
    )
    outer_perimeter = float(
        sum(cv2.arcLength(contour, True) for contour in external_contours)
    )

    hull_points = np.vstack(external_contours)
    hull = cv2.convexHull(hull_points)
    hull_area = float(cv2.contourArea(hull))

    result.update({
        "hole_count": int(hole_count),
        "contour_area_px2": round(net_contour_area, 4),
        "convex_hull_area_px2": round(hull_area, 4),
        "outer_perimeter_px": round(outer_perimeter, 4),
        "total_perimeter_px": round(total_perimeter, 4),
    })

    if pixel_area < MIN_PIXELS_FOR_SHAPE_DESCRIPTORS:
        result["descriptor_quality"] = "LOW_RESOLUTION"
        result["descriptor_notes"].append(
            f"FEWER_THAN_{MIN_PIXELS_FOR_SHAPE_DESCRIPTORS}_PIXELS"
        )
        return result

    if net_contour_area <= 0 or hull_area <= 0 or total_perimeter <= 0:
        result["descriptor_quality"] = "DEGENERATE"
        result["descriptor_notes"].append(
            "ZERO_OR_DEGENERATE_CONTOUR_MEASUREMENT"
        )
        return result

    solidity = net_contour_area / hull_area
    circularity = 4.0 * math.pi * net_contour_area / (total_perimeter ** 2)

    if not (0.0 <= solidity <= 1.0 + 1e-6):
        result["descriptor_quality"] = "INVALID"
        result["descriptor_notes"].append("SOLIDITY_OUT_OF_RANGE")
        return result

    if not (0.0 < circularity <= 1.0 + 1e-6):
        result["descriptor_quality"] = "INVALID"
        result["descriptor_notes"].append("CIRCULARITY_OUT_OF_RANGE")
        return result

    result["solidity"] = round(float(solidity), 6)
    result["circularity"] = round(float(circularity), 6)
    result["descriptor_quality"] = "COMPUTED"
    return result


def measure_region(
    labels: np.ndarray,
    stats: np.ndarray,
    centroids: np.ndarray,
    label_id: int,
) -> dict[str, Any]:
    x = int(stats[label_id, cv2.CC_STAT_LEFT])
    y = int(stats[label_id, cv2.CC_STAT_TOP])
    width = int(stats[label_id, cv2.CC_STAT_WIDTH])
    height = int(stats[label_id, cv2.CC_STAT_HEIGHT])
    pixel_area = int(stats[label_id, cv2.CC_STAT_AREA])

    cx = float(centroids[label_id][0])
    cy = float(centroids[label_id][1])

    local_labels = labels[y:y + height, x:x + width]
    region_crop = (local_labels == label_id).astype(np.uint8)

    bbox_area = width * height
    aspect_ratio = width / height if height else None
    extent = pixel_area / bbox_area if bbox_area else None
    equivalent_diameter = math.sqrt(4.0 * pixel_area / math.pi)

    descriptors = measure_contour_descriptors(region_crop, pixel_area)

    return {
        "region_id": f"region_{label_id:04d}",
        "label_id": int(label_id),
        "area_pixels": pixel_area,
        "bbox_xywh": [x, y, width, height],
        "centroid_xy": [round(cx, 4), round(cy, 4)],
        "aspect_ratio": round(float(aspect_ratio), 6) if aspect_ratio is not None else None,
        "extent": round(float(extent), 6) if extent is not None else None,
        "equivalent_diameter_px": round(equivalent_diameter, 4),
        **descriptors,
    }


def region_size_distribution(regions: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    bins = {
        "single_pixel": [],
        "2_to_10_pixels": [],
        "11_to_100_pixels": [],
        "over_100_pixels": [],
    }

    for region in regions:
        area = int(region["area_pixels"])
        if area == 1:
            bins["single_pixel"].append(area)
        elif 2 <= area <= 10:
            bins["2_to_10_pixels"].append(area)
        elif 11 <= area <= 100:
            bins["11_to_100_pixels"].append(area)
        else:
            bins["over_100_pixels"].append(area)

    return {
        name: {
            "region_count": len(areas),
            "total_pixels": int(sum(areas)),
        }
        for name, areas in bins.items()
    }


def extract_component_geometry(
    component: dict[str, Any],
    expected_shape: tuple[int, int] | None,
) -> dict[str, Any]:
    filename = component["filename"]
    mask_path = MASKS_DIR / filename
    binary_mask = load_binary_mask(mask_path, expected_shape)

    pixel_count = int(np.count_nonzero(binary_mask))
    manifest_pixel_count = component.get("pixel_count")
    count_matches = (
        pixel_count == manifest_pixel_count
        if manifest_pixel_count is not None
        else None
    )

    result: dict[str, Any] = {
        "name": component["name"],
        "stencil_value": component["stencil_value"],
        "mask_filename": filename,
        "pixel_count": pixel_count,
        "manifest_pixel_count": manifest_pixel_count,
        "pixel_count_matches_manifest": count_matches,
        "regions": [],
        "connected_region_count": 0,
        "region_size_distribution": region_size_distribution([]),
        "largest_region": None,
        "largest_region_fraction": None,
        "non_largest_pixel_count": 0,
        "visible_pixel_extent_bbox_xywh": None,
        "dominant_region_bbox_xywh": None,
        "pixel_weighted_centroid_xy": None,
        "mask_status": None,
        "geometry_status": None,
        "review_required_geometry": False,
        "review_reasons": [],
    }

    if count_matches is False:
        result["review_required_geometry"] = True
        result["review_reasons"].append("PIXEL_COUNT_MISMATCH_WITH_MANIFEST")

    if pixel_count == 0:
        result["mask_status"] = "EMPTY_MASK"
        result["geometry_status"] = "NO_GEOMETRY"
        result["review_required_geometry"] = True
        result["review_reasons"].append("NO_PIXELS_IN_REFERENCE_MASK")
        return result

    number_of_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_mask,
        connectivity=CONNECTIVITY,
        ltype=cv2.CV_32S,
    )

    region_count = number_of_labels - 1
    foreground_stats = stats[1:]
    region_areas = foreground_stats[:, cv2.CC_STAT_AREA].astype(np.int64)
    calculated_pixel_count = int(region_areas.sum())

    if calculated_pixel_count != pixel_count:
        raise RuntimeError(
            f"Pixel accounting mismatch for {component['name']}: "
            f"mask={pixel_count}, regions={calculated_pixel_count}."
        )

    regions = [
        measure_region(labels, stats, centroids, label_id)
        for label_id in range(1, number_of_labels)
    ]

    regions.sort(key=lambda region: region["area_pixels"], reverse=True)

    result["regions"] = regions
    result["connected_region_count"] = region_count
    result["region_size_distribution"] = region_size_distribution(regions)

    min_x = int(foreground_stats[:, cv2.CC_STAT_LEFT].min())
    min_y = int(foreground_stats[:, cv2.CC_STAT_TOP].min())
    max_x = int((
        foreground_stats[:, cv2.CC_STAT_LEFT]
        + foreground_stats[:, cv2.CC_STAT_WIDTH]
    ).max())
    max_y = int((
        foreground_stats[:, cv2.CC_STAT_TOP]
        + foreground_stats[:, cv2.CC_STAT_HEIGHT]
    ).max())

    result["visible_pixel_extent_bbox_xywh"] = [
        min_x, min_y, max_x - min_x, max_y - min_y
    ]

    weighted_x = float(np.sum(centroids[1:, 0] * region_areas))
    weighted_y = float(np.sum(centroids[1:, 1] * region_areas))
    result["pixel_weighted_centroid_xy"] = [
        round(weighted_x / pixel_count, 4),
        round(weighted_y / pixel_count, 4),
    ]

    largest = regions[0]
    largest_area = int(largest["area_pixels"])
    result["largest_region"] = {
        "region_id": largest["region_id"],
        "area_pixels": largest_area,
    }
    result["largest_region_fraction"] = round(largest_area / pixel_count, 6)
    result["dominant_region_bbox_xywh"] = largest["bbox_xywh"]
    result["non_largest_pixel_count"] = pixel_count - largest_area

    result["mask_status"] = "NON_EMPTY_MASK"

    if region_count == 1:
        result["geometry_status"] = "SINGLE_CONNECTED_REGION"
    else:
        result["geometry_status"] = "MULTIPLE_CONNECTED_REGIONS"
        result["review_required_geometry"] = True
        result["review_reasons"].append("MULTIPLE_CONNECTED_REGIONS")

    if any(
        region["descriptor_quality"] in {"LOW_RESOLUTION", "DEGENERATE", "INVALID"}
        for region in regions
    ):
        result["review_required_geometry"] = True
        result["review_reasons"].append("ONE_OR_MORE_REGIONS_HAVE_UNRELIABLE_SHAPE_DESCRIPTORS")

    if count_matches is False:
        result["geometry_status"] = "PIXEL_COUNT_MISMATCH"

    return result


def build_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    distribution_names = (
        "single_pixel",
        "2_to_10_pixels",
        "11_to_100_pixels",
        "over_100_pixels",
    )

    overall_distribution = {}
    for bin_name in distribution_names:
        overall_distribution[bin_name] = {
            "region_count": sum(
                item["region_size_distribution"][bin_name]["region_count"]
                for item in results
            ),
            "total_pixels": sum(
                item["region_size_distribution"][bin_name]["total_pixels"]
                for item in results
            ),
        }

    return {
        "total_components": len(results),
        "components_with_geometry": sum(item["pixel_count"] > 0 for item in results),
        "components_missing_from_reference": sum(item["pixel_count"] == 0 for item in results),
        "single_region_components": sum(item["connected_region_count"] == 1 for item in results),
        "multi_region_components": sum(item["connected_region_count"] > 1 for item in results),
        "components_requiring_review": sum(item["review_required_geometry"] for item in results),
        "manifest_pixel_count_mismatches": sum(
            item["pixel_count_matches_manifest"] is False for item in results
        ),
        "total_connected_regions": sum(item["connected_region_count"] for item in results),
        "total_foreground_pixels": sum(item["pixel_count"] for item in results),
        "region_size_distribution": overall_distribution,
    }


def save_geometry(results: list[dict[str, Any]], manifest: dict[str, Any]) -> dict[str, Any]:
    output = {
        "project_id": manifest.get("project_id", PROJECT_ID),
        "source_manifest": "component_manifest.json",
        "coordinate_system": {
            "origin": "top_left",
            "x_direction": "right",
            "y_direction": "down",
            "units": "pixels",
        },
        "connected_component_connectivity": CONNECTIVITY,
        "shape_descriptor_settings": {
            "minimum_pixels_for_shape_descriptors": MIN_PIXELS_FOR_SHAPE_DESCRIPTORS,
            "threshold_filters_pixels_or_regions": False,
            "solidity_definition": "net_contour_area / convex_hull_contour_area",
            "circularity_definition": "4*pi*net_contour_area / total_contour_perimeter^2",
        },
        "summary": build_summary(results),
        "components": results,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = OUTPUT_PATH.with_suffix(".json.tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, allow_nan=False)
    temporary_path.replace(OUTPUT_PATH)
    return output


def main() -> None:
    print("\n" + "=" * 68)
    print("CAD COMPONENT GEOMETRY EXTRACTION")
    print("=" * 68)
    print(f"Project directory: {CAD_REFERENCE_DIR}")

    manifest = load_manifest(MANIFEST_PATH)
    components = manifest["components"]
    validate_component_records(components)
    shape = expected_2d_shape(manifest)

    print(f"Expected components: {len(components)}")
    if shape is not None:
        print(f"Expected component-mask dimensions: {shape}")

    results: list[dict[str, Any]] = []
    for index, component in enumerate(components, start=1):
        geometry = extract_component_geometry(component, shape)
        results.append(geometry)
        print(
            f"[{index:02d}/{len(components):02d}] "
            f"{geometry['name']} | "
            f"pixels={geometry['pixel_count']:,} | "
            f"regions={geometry['connected_region_count']:,} | "
            f"largest_fraction={geometry['largest_region_fraction']} | "
            f"status={geometry['geometry_status']}"
        )

    output = save_geometry(results, manifest)
    summary = output["summary"]

    print("\n" + "=" * 68)
    print("GEOMETRY EXTRACTION SUMMARY")
    print("=" * 68)
    for key in (
        "total_components",
        "components_with_geometry",
        "components_missing_from_reference",
        "single_region_components",
        "multi_region_components",
        "components_requiring_review",
        "manifest_pixel_count_mismatches",
        "total_connected_regions",
        "total_foreground_pixels",
    ):
        print(f"{key}: {summary[key]}")

    print("\nREGION SIZE DISTRIBUTION")
    for name, values in summary["region_size_distribution"].items():
        print(
            f"{name}: {values['region_count']} regions, "
            f"{values['total_pixels']:,} pixels"
        )

    print(f"\nSaved: {OUTPUT_PATH}")
    print("GEOMETRY EXTRACTION COMPLETED")
    print("=" * 68)


if __name__ == "__main__":
    main()
