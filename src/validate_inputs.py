
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from load_inputs import load_project


def extract_component_records(part_map):

    records = []
    issues = []

    if isinstance(part_map, dict):
        entries = part_map.items()

    elif isinstance(part_map, list):
        entries = [("root", part_map)]

    else:
        return [], ["Unexpected JSON root structure"]

    for mask_name, items in entries:

        if isinstance(items, dict):
            items = [items]

        if not isinstance(items, list):
            continue

        for index, item in enumerate(items):

            if not isinstance(item, dict):
                issues.append(
                    f"Invalid component entry: {mask_name}, index {index}"
                )
                continue

            name = item.get("Name")
            stencil = item.get("StencilValue")

            if not isinstance(name, str) or not name.strip():
                issues.append(
                    f"Missing or invalid Name: {mask_name}, index {index}"
                )
                continue

            if (
                isinstance(stencil, bool)
                or not isinstance(stencil, int)
            ):
                issues.append(
                    f"Invalid StencilValue for {name}"
                )
                continue

            records.append({
                "mask_name": mask_name,
                "name": name.strip(),
                "stencil_value": stencil,
                "node_id": item.get("NodeId")
            })

    if not records:
        issues.append("No valid component records found")

    return records, issues


def inspect_mask(mask):

    result = {
        "shape": list(mask.shape),
        "dtype": str(mask.dtype),
        "channels": 1 if mask.ndim == 2 else mask.shape[2],
        "channels_identical": None,
        "unique_values_per_channel": [],
        "unique_colors": [],
        "unique_color_count": 0
    }

    if mask.ndim == 2:

        values, counts = np.unique(
            mask,
            return_counts=True
        )

        result["unique_values_per_channel"] = [
            values.astype(int).tolist()
        ]

        result["unique_color_count"] = len(values)

        result["unique_colors"] = [
            {
                "value": int(value),
                "pixel_count": int(count)
            }
            for value, count in zip(values, counts)
        ][:30]

        result["channels_identical"] = True

        return result

    if mask.ndim != 3:
        raise ValueError(
            f"Unsupported mask dimensions: {mask.shape}"
        )

    channels = mask.shape[2]

    for channel_index in range(channels):

        values = np.unique(mask[:, :, channel_index])

        result["unique_values_per_channel"].append(
            values.astype(int).tolist()
        )

    if channels == 3:

        result["channels_identical"] = bool(
            np.array_equal(mask[:, :, 0], mask[:, :, 1])
            and np.array_equal(mask[:, :, 1], mask[:, :, 2])
        )

        pixels = mask.reshape(-1, 3).astype(np.uint32)

        packed = (
            (pixels[:, 0] << 16)
            | (pixels[:, 1] << 8)
            | pixels[:, 2]
        )

        unique, counts = np.unique(
            packed,
            return_counts=True
        )

        result["unique_color_count"] = len(unique)

        order = np.argsort(counts)[::-1][:30]

        for index in order:

            value = int(unique[index])

            b = (value >> 16) & 255
            g = (value >> 8) & 255
            r = value & 255

            result["unique_colors"].append({
                "bgr": [b, g, r],
                "pixel_count": int(counts[index])
            })

    return result


def check_stencil_mapping(records, mask):

    if mask.ndim == 2:
        label_mask = mask
        active_channel = None

    elif mask.ndim == 3:

        varying_channels = [
            i for i in range(mask.shape[2])
            if np.unique(mask[:, :, i]).size > 1
        ]

        if len(varying_channels) == 1:

            active_channel = varying_channels[0]
            label_mask = mask[:, :, active_channel]

        else:
            return {
                "status": "INCONCLUSIVE",
                "reason": "Cannot identify a unique label channel."
            }

    else:
        return {
            "status": "INCONCLUSIVE",
            "reason": "Unsupported mask dimensions."
        }

    available_values = set(
        np.unique(label_mask).astype(int).tolist()
    )

    expected_values = sorted({
        record["stencil_value"]
        for record in records
    })

    present_values = sorted(
        value for value in expected_values
        if value in available_values
    )

    missing_values = sorted(
        value for value in expected_values
        if value not in available_values
    )

    component_pixel_counts = {}

    for record in records:

        value = record["stencil_value"]

        pixel_count = int(
            np.count_nonzero(label_mask == value)
        )

        component_pixel_counts[record["name"]] = {
            "stencil_value": value,
            "pixel_count": pixel_count,
            "status": (
                "PRESENT_IN_MASK"
                if pixel_count > 0
                else "MISSING_FROM_MASK"
            )
        }

    channel_names = {
        0: "Blue",
        1: "Green",
        2: "Red"
    }

    return {
        "status": (
            "PASS" if not missing_values
            else "WARNING"
        ),

        "encoding": (
            "single_channel"
            if active_channel is None
            else "single_active_channel_in_multichannel_mask"
        ),

        "active_channel_index": active_channel,

        "active_channel_name": (
            None if active_channel is None
            else channel_names.get(
                active_channel,
                f"Channel_{active_channel}"
            )
        ),

        "total_expected": len(expected_values),

        "total_present": len(present_values),

        "total_missing": len(missing_values),

        "present_stencil_values": present_values,

        "missing_stencil_values": missing_values,

        "component_pixel_counts": component_pixel_counts
    }



def validate_project(project):

    report = {
        "project_id": project.project_id,
        "checks": {},
        "component_inventory": {},
        "mask_diagnostics": {},
        "stencil_mapping": {},
        "warnings": [],
        "errors": []
    }

    cad_shape = project.cad_image.shape[:2]
    mask_shape = project.mask_image.shape[:2]

    dimensions_match = cad_shape == mask_shape

    report["checks"]["cad_mask_dimensions"] = {
        "status": "PASS" if dimensions_match else "FAIL",
        "cad_dimensions": list(cad_shape),
        "mask_dimensions": list(mask_shape)
    }

    if not dimensions_match:
        report["errors"].append(
            "CAD image and segmentation mask dimensions differ."
        )

    report["mask_diagnostics"] = inspect_mask(
        project.mask_image
    )

    records, json_issues = extract_component_records(
        project.part_map
    )

    report["component_inventory"] = {
        "total_valid_components": len(records),
        "components": records
    }

    for issue in json_issues:
        report["warnings"].append(issue)

    names = [record["name"] for record in records]

    duplicate_names = sorted({
        name for name in names
        if names.count(name) > 1
    })

    grouped_stencils = defaultdict(list)

    for record in records:
        grouped_stencils[record["mask_name"]].append(
            record["stencil_value"]
        )

    duplicate_stencils = {}

    for mask_name, stencil_values in grouped_stencils.items():

        duplicates = sorted({
            value for value in stencil_values
            if stencil_values.count(value) > 1
        })

        if duplicates:
            duplicate_stencils[mask_name] = duplicates

    report["component_inventory"]["duplicate_names"] = (
        duplicate_names
    )

    report["component_inventory"]["duplicate_stencils"] = (
        duplicate_stencils
    )

    if duplicate_names:
        report["warnings"].append(
            f"Duplicate component names: {duplicate_names}"
        )

    if duplicate_stencils:
        report["warnings"].append(
            f"Duplicate stencil values: {duplicate_stencils}"
        )

    invalid_stencils = [
        record["stencil_value"]
        for record in records
        if not 0 <= record["stencil_value"] <= 255
    ]

    if invalid_stencils:
        report["errors"].append(
            f"Stencil values outside uint8 range: {invalid_stencils}"
        )

    mapping = check_stencil_mapping(
        records,
        project.mask_image
    )

    report["stencil_mapping"] = mapping

    if mapping["status"] == "WARNING":
        report["warnings"].append(
            "Some stencil values were not found in the mask."
        )

    elif mapping["status"] == "INCONCLUSIVE":
        report["warnings"].append(
            "Stencil mapping could not be verified automatically."
        )

    report["checks"]["physical_captures"] = {
        "status": (
            "PASS" if project.captures else "FAIL"
        ),
        "total": len(project.captures),
        "files": [
            capture.filename
            for capture in project.captures
        ]
    }

    report["overall_status"] = (
        "FAIL" if report["errors"]
        else "PASS_WITH_WARNINGS" if report["warnings"]
        else "PASS"
    )

    return report


if __name__ == "__main__":

    root = Path(__file__).resolve().parents[1]

    project_dir = (
        root / "data" / "input" / "sample_001"
    )

    output_dir = (
        root / "data" / "output" / "sample_001"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    project = load_project(project_dir)

    report = validate_project(project)

    report_path = output_dir / "validation_report.json"

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\n" + "=" * 55)
    print("INPUT VALIDATION REPORT")
    print("=" * 55)

    print("Project:", report["project_id"])

    print(
        "CAD dimensions:",
        report["checks"]["cad_mask_dimensions"]["cad_dimensions"]
    )

    print(
        "Mask dimensions:",
        report["mask_diagnostics"]["shape"]
    )

    print(
        "Mask channels:",
        report["mask_diagnostics"]["channels"]
    )

    print(
        "Channels identical:",
        report["mask_diagnostics"]["channels_identical"]
    )

    print(
        "Unique mask colors:",
        report["mask_diagnostics"]["unique_color_count"]
    )

    print(
        "Expected components:",
        report["component_inventory"]["total_valid_components"]
    )

    print(
        "Stencil mapping:",
        report["stencil_mapping"]["status"]
    )

    print(
        "Physical captures:",
        report["checks"]["physical_captures"]["total"]
    )

    print("\nWARNINGS:")

    for warning in report["warnings"]:
        print("-", warning)

    print("\nERRORS:")

    for error in report["errors"]:
        print("-", error)

    print("\nOVERALL STATUS:", report["overall_status"])

    print("\nReport saved to:", report_path)

    print("=" * 55)
