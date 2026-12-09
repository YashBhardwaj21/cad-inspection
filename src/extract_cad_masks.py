
import json
import re
from pathlib import Path

import cv2
import numpy as np

from load_inputs import load_project


PROJECT_DIR = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "input"
    / "sample_001"
)

OUTPUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "output"
    / "sample_001"
    / "cad_reference"
)


def extract_component_records(part_map):

    records = []

    if not isinstance(part_map, dict):
        raise ValueError(
            "Expected JSON root to be a dictionary."
        )

    for mask_name, entries in part_map.items():

        if isinstance(entries, dict):
            entries = [entries]

        if not isinstance(entries, list):
            raise ValueError(
                f"Invalid component list under {mask_name}"
            )

        for index, item in enumerate(entries):

            if not isinstance(item, dict):
                raise ValueError(
                    f"Invalid component entry: {mask_name}, index {index}"
                )

            name = item.get("Name")
            stencil = item.get("StencilValue")

            if not isinstance(name, str) or not name.strip():
                raise ValueError(
                    f"Missing component name: {mask_name}, index {index}"
                )

            if (
                isinstance(stencil, bool)
                or not isinstance(stencil, int)
                or not 0 <= stencil <= 255
            ):
                raise ValueError(
                    f"Invalid stencil value for {name}: {stencil}"
                )

            records.append({
                "mask_name": mask_name,
                "name": name.strip(),
                "stencil_value": stencil,
                "node_id": item.get("NodeId")
            })

    if not records:
        raise ValueError(
            "No component records found in JSON."
        )

    identities = [
        (r["mask_name"], r["stencil_value"])
        for r in records
    ]

    if len(identities) != len(set(identities)):
        raise ValueError(
            "Duplicate stencil values found in component mapping."
        )

    return records


def get_label_channel(mask):

    if mask.ndim == 2:
        return mask, None

    if mask.ndim != 3:
        raise ValueError(
            f"Unsupported mask shape: {mask.shape}"
        )

    varying_channels = []

    for channel_index in range(mask.shape[2]):

        unique_values = np.unique(
            mask[:, :, channel_index]
        )

        if len(unique_values) > 1:
            varying_channels.append(channel_index)

    if len(varying_channels) != 1:
        raise ValueError(
            "Cannot identify a unique label channel. "
            f"Varying channels: {varying_channels}"
        )

    channel_index = varying_channels[0]

    label_mask = mask[:, :, channel_index]

    return label_mask, channel_index


def make_component_filename(name, stencil_value):

    slug = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        name
    ).strip("_").lower()

    if not slug:
        slug = "component"

    return f"{stencil_value:03d}_{slug}.png"


def get_component_color(stencil_value):

    hue = (stencil_value * 37) % 180

    hsv = np.uint8([[
        [hue, 220, 255]
    ]])

    bgr = cv2.cvtColor(
        hsv,
        cv2.COLOR_HSV2BGR
    )[0, 0]

    return tuple(int(value) for value in bgr)


def extract_component_masks(
    label_mask,
    records,
    output_dir
):

    masks_dir = output_dir / "component_masks"

    masks_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    height, width = label_mask.shape

    color_mask = np.zeros(
        (height, width, 3),
        dtype=np.uint8
    )

    component_results = []

    for record in records:

        name = record["name"]
        stencil = record["stencil_value"]

        binary_mask = (
            label_mask == stencil
        ).astype(np.uint8)

        pixel_count = int(
            np.count_nonzero(binary_mask)
        )

        filename = make_component_filename(
            name,
            stencil
        )

        mask_path = masks_dir / filename

        saved_mask = binary_mask * 255

        success = cv2.imwrite(
            str(mask_path),
            saved_mask
        )

        if not success:
            raise IOError(
                f"Failed to save component mask: {mask_path}"
            )

        status = (
            "PRESENT_IN_MASK"
            if pixel_count > 0
            else "MISSING_FROM_MASK"
        )

        centroid = None
        bbox = None

        if pixel_count > 0:

            contours, _ = cv2.findContours(
                binary_mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            if contours:

                x, y, w, h = cv2.boundingRect(
                    np.vstack(contours)
                )

                bbox = [int(x), int(y), int(w), int(h)]

            moments = cv2.moments(binary_mask)

            if moments["m00"] > 0:

                cx = moments["m10"] / moments["m00"]
                cy = moments["m01"] / moments["m00"]

                centroid = [
                    round(float(cx), 2),
                    round(float(cy), 2)
                ]

            color = get_component_color(stencil)

            color_mask[binary_mask > 0] = color

        else:
            color = None

        component_results.append({

            **record,

            "filename": filename,

            "pixel_count": pixel_count,

            "status": status,

            "bbox": bbox,

            "centroid": centroid,

            "color_bgr": (
                list(color)
                if color is not None
                else None
            )

        })

        print(
            f"[{status}] "
            f"{name} | "
            f"Stencil: {stencil} | "
            f"Pixels: {pixel_count}"
        )

    return component_results, color_mask


def save_visualizations(
    cad_image,
    color_mask,
    output_dir
):

    color_path = (
        output_dir / "segmentation_color_mask.png"
    )

    overlay_path = (
        output_dir / "segmentation_visualization.png"
    )

    cv2.imwrite(
        str(color_path),
        color_mask
    )

    visualization = cv2.addWeighted(
        cad_image,
        0.65,
        color_mask,
        0.35,
        0
    )

    cv2.imwrite(
        str(overlay_path),
        visualization
    )

    return color_path, overlay_path


def main():

    print("\n" + "=" * 60)
    print("CAD COMPONENT MASK EXTRACTION")
    print("=" * 60)

    project = load_project(PROJECT_DIR)

    label_mask, channel_index = get_label_channel(
        project.mask_image
    )

    print(
        f"\nActive label channel: {channel_index}"
    )

    records = extract_component_records(
        project.part_map
    )

    print(
        f"Expected components: {len(records)}"
    )

    results, color_mask = extract_component_masks(
        label_mask,
        records,
        OUTPUT_DIR
    )

    expected_values = {
        record["stencil_value"]
        for record in records
    }

    actual_values = set(
        np.unique(label_mask).astype(int).tolist()
    )

    unassigned_values = sorted(
        actual_values - expected_values - {0}
    )

    color_path, overlay_path = save_visualizations(
        project.cad_image,
        color_mask,
        OUTPUT_DIR
    )

    present_count = sum(
        item["pixel_count"] > 0
        for item in results
    )

    missing_count = len(results) - present_count

    manifest = {

        "project_id": project.project_id,

        "source_mask": str(
            project.source_paths["mask"]
        ),

        "mask_shape": list(
            project.mask_image.shape
        ),

        "active_channel_index": channel_index,

        "total_expected_components": len(results),

        "components_present_in_mask": present_count,

        "components_missing_from_mask": missing_count,

        "unassigned_mask_values": unassigned_values,

        "components": results
    }

    manifest_path = (
        OUTPUT_DIR / "component_manifest.json"
    )

    with open(
        manifest_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("EXTRACTION SUMMARY")
    print("=" * 60)

    print("Expected components:", len(results))
    print("Non-empty masks:", present_count)
    print("Empty masks:", missing_count)

    print(
        "Unassigned mask values:",
        unassigned_values
    )

    print("\nOUTPUT FILES")

    print("Component masks:", OUTPUT_DIR / "component_masks")
    print("Manifest:", manifest_path)
    print("Color mask:", color_path)
    print("CAD overlay:", overlay_path)

    print("\nEXTRACTION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
