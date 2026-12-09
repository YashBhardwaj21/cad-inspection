from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
PROJECT_ID = "sample_001"

PROJECT_INPUT_DIR = ROOT_DIR / "data" / "input" / PROJECT_ID
CAD_IMAGE_PATH = PROJECT_INPUT_DIR / "FG_00.png"

CAD_REFERENCE_DIR = (
    ROOT_DIR / "data" / "output" / PROJECT_ID / "cad_reference"
)
MASKS_DIR = CAD_REFERENCE_DIR / "component_masks"
GEOMETRY_PATH = CAD_REFERENCE_DIR / "component_geometry.json"

VISUALIZATION_DIR = CAD_REFERENCE_DIR / "geometry_visualizations"
REGION_DETAIL_DIR = VISUALIZATION_DIR / "component_region_details"

SHEET_COLUMNS = 4
TILE_WIDTH = 440
TILE_HEIGHT = 292
HEADER_HEIGHT = 54
IMAGE_HEIGHT = 208
FOOTER_HEIGHT = TILE_HEIGHT - HEADER_HEIGHT - IMAGE_HEIGHT

DETAIL_REGIONS_PER_COMPONENT = 16
DETAIL_COLUMNS = 4
DETAIL_TILE_WIDTH = 240
DETAIL_TILE_HEIGHT = 184
DETAIL_HEADER_HEIGHT = 40
DETAIL_IMAGE_HEIGHT = 136

BACKGROUND = (27, 31, 37)
PANEL_BACKGROUND = (39, 45, 53)
TEXT_COLOR = (235, 239, 244)
MUTED_TEXT = (165, 175, 187)
DOMINANT_COLOR = (70, 220, 125)
FRAGMENT_COLOR = (30, 155, 245)
CENTROID_COLOR = (245, 245, 245)


def read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Geometry JSON not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict) or not isinstance(data.get("components"), list):
        raise ValueError("component_geometry.json must contain a components list")

    return data


def read_color_image(path: Path, description: str) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode {description}: {path}")

    return image


def safe_mask_path(filename: str) -> Path:
    if not isinstance(filename, str) or Path(filename).name != filename:
        raise ValueError(f"Unsafe component mask filename: {filename!r}")

    path = MASKS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Component mask not found: {path}")

    return path


def read_binary_mask(filename: str, expected_shape: tuple[int, int]) -> np.ndarray:
    path = safe_mask_path(filename)
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if mask is None:
        raise ValueError(f"Could not decode component mask: {path}")

    if mask.ndim != 2:
        raise ValueError(
            f"Expected single-channel component mask: {path}; got {mask.shape}"
        )

    if mask.shape != expected_shape:
        raise ValueError(
            f"Component mask dimensions mismatch for {filename}: "
            f"expected {expected_shape}, got {mask.shape}"
        )

    values = set(np.unique(mask).tolist())
    if not values.issubset({0, 255}):
        raise ValueError(
            f"Mask {filename} is not binary 0/255; found values: {sorted(values)[:20]}"
        )

    return (mask == 255).astype(np.uint8)


def validate_component_records(data: dict[str, Any]) -> list[dict[str, Any]]:
    components = data["components"]
    if not components:
        raise ValueError("No components found in component_geometry.json")

    required = {"name", "stencil_value", "mask_filename", "pixel_count", "regions"}
    for index, component in enumerate(components):
        if not isinstance(component, dict):
            raise ValueError(f"Component record {index} is not an object")

        missing = required - set(component)
        if missing:
            raise ValueError(
                f"Component record {index} is missing fields: {sorted(missing)}"
            )

        if not isinstance(component["regions"], list):
            raise ValueError(
                f"Component {component['name']} has an invalid regions field"
            )

        if isinstance(component["pixel_count"], bool) or not isinstance(
            component["pixel_count"], int
        ):
            raise ValueError(f"Invalid pixel_count for {component['name']}")

    return components


def deterministic_color(value: int) -> tuple[int, int, int]:
    hue = int((value * 47 + 11) % 180)
    hsv = np.uint8([[[hue, 205, 245]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(channel) for channel in bgr)


def clip_bbox(
    bbox: list[int] | tuple[int, int, int, int],
    image_shape: tuple[int, int],
    margin: int = 0,
) -> tuple[int, int, int, int] | None:
    height, width = image_shape
    x, y, box_width, box_height = [int(value) for value in bbox]

    x1 = max(0, x - margin)
    y1 = max(0, y - margin)
    x2 = min(width, x + box_width + margin)
    y2 = min(height, y + box_height + margin)

    if x2 <= x1 or y2 <= y1:
        return None

    return x1, y1, x2, y2


def bbox_from_mask(mask: np.ndarray) -> list[int] | None:
    points = cv2.findNonZero(mask)
    if points is None:
        return None
    x, y, width, height = cv2.boundingRect(points)
    return [int(x), int(y), int(width), int(height)]


def fit_image(
    image: np.ndarray,
    target_width: int,
    target_height: int,
    nearest: bool = False,
) -> np.ndarray:
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    source_height, source_width = image.shape[:2]
    if source_height == 0 or source_width == 0:
        return np.zeros((target_height, target_width, 3), dtype=np.uint8)

    scale = min(target_width / source_width, target_height / source_height)
    new_width = max(1, int(round(source_width * scale)))
    new_height = max(1, int(round(source_height * scale)))

    interpolation = cv2.INTER_NEAREST if nearest else cv2.INTER_AREA
    resized = cv2.resize(image, (new_width, new_height), interpolation=interpolation)

    canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    offset_x = (target_width - new_width) // 2
    offset_y = (target_height - new_height) // 2
    canvas[offset_y:offset_y + new_height, offset_x:offset_x + new_width] = resized

    return canvas


def make_tile(
    title: str,
    subtitle: str,
    image: np.ndarray | None,
    empty_message: str | None = None,
) -> np.ndarray:
    tile = np.full((TILE_HEIGHT, TILE_WIDTH, 3), PANEL_BACKGROUND, dtype=np.uint8)

    title_text = title if len(title) <= 48 else title[:45] + "..."
    cv2.putText(
        tile, title_text, (12, 22), cv2.FONT_HERSHEY_SIMPLEX,
        0.53, TEXT_COLOR, 1, cv2.LINE_AA
    )
    cv2.putText(
        tile, subtitle[:68], (12, 43), cv2.FONT_HERSHEY_SIMPLEX,
        0.38, MUTED_TEXT, 1, cv2.LINE_AA
    )

    y0 = HEADER_HEIGHT
    if image is not None:
        preview = fit_image(image, TILE_WIDTH - 16, IMAGE_HEIGHT - 8, nearest=True)
        tile[y0 + 4:y0 + 4 + preview.shape[0], 8:8 + preview.shape[1]] = preview
    elif empty_message:
        cv2.putText(
            tile, empty_message, (18, y0 + 100), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, MUTED_TEXT, 1, cv2.LINE_AA
        )

    cv2.line(
        tile,
        (8, TILE_HEIGHT - FOOTER_HEIGHT),
        (TILE_WIDTH - 8, TILE_HEIGHT - FOOTER_HEIGHT),
        (70, 78, 88), 1
    )

    return tile


def save_contact_sheet(tiles: list[np.ndarray], output_path: Path) -> None:
    rows = max(1, int(np.ceil(len(tiles) / SHEET_COLUMNS)))
    sheet = np.full(
        (rows * TILE_HEIGHT, SHEET_COLUMNS * TILE_WIDTH, 3),
        BACKGROUND,
        dtype=np.uint8,
    )

    for index, tile in enumerate(tiles):
        row = index // SHEET_COLUMNS
        column = index % SHEET_COLUMNS
        y = row * TILE_HEIGHT
        x = column * TILE_WIDTH
        sheet[y:y + TILE_HEIGHT, x:x + TILE_WIDTH] = tile

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), sheet):
        raise IOError(f"Could not save visualization: {output_path}")


def safe_slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_").lower()
    return slug or "component"


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


def generate_component_contact_sheet(
    components: list[dict[str, Any]],
    image_shape: tuple[int, int],
) -> Path:
    tiles = []

    for component in components:
        mask = read_binary_mask(component["mask_filename"], image_shape)
        pixel_count = int(np.count_nonzero(mask))
        region_count = int(component.get("connected_region_count", len(component["regions"])))

        if pixel_count > 0:
            bbox = component.get("visible_pixel_extent_bbox_xywh") or bbox_from_mask(mask)
            clipped = clip_bbox(bbox, image_shape, margin=8) if bbox else None
            if clipped is None:
                crop = mask
            else:
                x1, y1, x2, y2 = clipped
                crop = mask[y1:y2, x1:x2]
            preview = np.where(crop > 0, 245, 8).astype(np.uint8)
            tile = make_tile(
                component["name"],
                f"Stencil {component['stencil_value']} | {pixel_count:,} pixels | {region_count:,} regions",
                preview,
            )
        else:
            tile = make_tile(
                component["name"],
                f"Stencil {component['stencil_value']} | 0 pixels",
                None,
                "EMPTY MASK — no reference pixels",
            )

        tiles.append(tile)

    output_path = VISUALIZATION_DIR / "component_contact_sheet.png"
    save_contact_sheet(tiles, output_path)
    return output_path


def connected_component_data(mask: np.ndarray):
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8,
        ltype=cv2.CV_32S,
    )
    return count, labels, stats, centroids


def find_largest_region_record(component: dict[str, Any]) -> dict[str, Any] | None:
    regions = component.get("regions", [])
    if not regions:
        return None
    return max(regions, key=lambda region: int(region.get("area_pixels", 0)))


def extract_region_crop(
    labels: np.ndarray,
    region: dict[str, Any],
) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    label_id = int(region["label_id"])
    bbox = region.get("bbox_xywh")
    if not bbox:
        return None

    x, y, width, height = [int(value) for value in bbox]
    image_height, image_width = labels.shape

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(image_width, x + width)
    y2 = min(image_height, y + height)

    if x2 <= x1 or y2 <= y1:
        return None

    local_labels = labels[y1:y2, x1:x2]
    region_crop = (local_labels == label_id).astype(np.uint8) * 255

    if int(np.count_nonzero(region_crop)) != int(region["area_pixels"]):
        return None

    return region_crop, (x1, y1, x2, y2)


def validate_region_records(
    component: dict[str, Any],
    labels: np.ndarray,
    stats: np.ndarray,
) -> None:
    component_regions = component.get("regions", [])
    expected_label_ids = set(range(1, len(component_regions) + 1))
    observed_label_ids = {int(region["label_id"]) for region in component_regions}

    actual_label_ids = set(range(1, stats.shape[0]))
    if observed_label_ids != actual_label_ids:
        raise ValueError(
            f"Connected-region label IDs changed for {component['name']}: "
            f"JSON has {len(observed_label_ids)}, mask has {len(actual_label_ids)}"
        )

    if len(observed_label_ids) != len(component_regions):
        raise ValueError(
            f"Duplicate connected-region label IDs for {component['name']}"
        )

    for region in component_regions:
        label_id = int(region["label_id"])
        actual_area = int(stats[label_id, cv2.CC_STAT_AREA])
        expected_area = int(region["area_pixels"])
        if actual_area != expected_area:
            raise ValueError(
                f"Region area mismatch for {component['name']} / "
                f"{region.get('region_id')}: JSON={expected_area}, mask={actual_area}"
            )


def generate_dominant_regions_sheet(
    components: list[dict[str, Any]],
    image_shape: tuple[int, int],
) -> Path:
    tiles = []

    for component in components:
        pixel_count = int(component["pixel_count"])
        largest = find_largest_region_record(component)

        if pixel_count == 0 or largest is None:
            tiles.append(make_tile(
                component["name"],
                f"Stencil {component['stencil_value']} | no dominant region",
                None,
                "NO DOMINANT REGION",
            ))
            continue

        mask = read_binary_mask(component["mask_filename"], image_shape)
        count, labels, stats, _ = connected_component_data(mask)
        validate_region_records(component, labels, stats)

        label_id = int(largest["label_id"])
        if label_id <= 0 or label_id >= count:
            raise ValueError(
                f"Invalid label_id {label_id} for {component['name']}"
            )

        extracted = extract_region_crop(labels, largest)
        if extracted is None:
            raise ValueError(
                f"Could not reproduce dominant region for {component['name']}"
            )

        region_crop, (x1, y1, x2, y2) = extracted
        margin = 14
        cx1 = max(0, x1 - margin)
        cy1 = max(0, y1 - margin)
        cx2 = min(image_shape[1], x2 + margin)
        cy2 = min(image_shape[0], y2 + margin)

        context = np.zeros((cy2 - cy1, cx2 - cx1), dtype=np.uint8)
        context[y1 - cy1:y2 - cy1, x1 - cx1:x2 - cx1] = region_crop

        preview = np.zeros((*context.shape, 3), dtype=np.uint8)
        preview[context > 0] = DOMINANT_COLOR

        fraction = component.get("largest_region_fraction")
        fraction_text = (
            f"{100.0 * float(fraction):.2f}% of component pixels"
            if fraction is not None else "fraction unavailable"
        )
        centroid = largest.get("centroid_xy")
        centroid_text = (
            f" | centroid ({float(centroid[0]):.1f}, {float(centroid[1]):.1f})"
            if centroid else ""
        )

        tile = make_tile(
            component["name"],
            f"Stencil {component['stencil_value']} | {largest['area_pixels']:,} px | {fraction_text}{centroid_text}",
            preview,
        )
        tiles.append(tile)

    output_path = VISUALIZATION_DIR / "dominant_regions.png"
    save_contact_sheet(tiles, output_path)
    return output_path


def generate_fragment_distribution_sheet(
    components: list[dict[str, Any]],
    image_shape: tuple[int, int],
) -> Path:
    tiles = []

    for component in components:
        pixel_count = int(component["pixel_count"])
        regions = component.get("regions", [])

        if pixel_count == 0 or not regions:
            tiles.append(make_tile(
                component["name"],
                f"Stencil {component['stencil_value']} | 0 regions",
                None,
                "NO FRAGMENTS",
            ))
            continue

        bbox = component.get("visible_pixel_extent_bbox_xywh")
        clipped = clip_bbox(bbox, image_shape, margin=4) if bbox else None
        if clipped is None:
            tiles.append(make_tile(
                component["name"],
                f"Stencil {component['stencil_value']} | bbox unavailable",
                None,
                "BOUNDING BOX UNAVAILABLE",
            ))
            continue

        x1, y1, x2, y2 = clipped
        crop_width = x2 - x1
        crop_height = y2 - y1

        fragment_canvas = np.zeros((crop_height, crop_width, 3), dtype=np.uint8)
        mask = read_binary_mask(component["mask_filename"], image_shape)
        _, labels, stats, _ = connected_component_data(mask)
        validate_region_records(component, labels, stats)
        fragment_crop = mask[y1:y2, x1:x2]
        fragment_canvas[fragment_crop > 0] = (72, 78, 86)

        largest = find_largest_region_record(component)
        largest_id = largest.get("region_id") if largest else None

        display_scale = min(
            (TILE_WIDTH - 16) / crop_width,
            (IMAGE_HEIGHT - 8) / crop_height,
        )
        largest_radius = max(2, min(12, int(round(2.0 / display_scale))))
        fragment_radius = max(1, min(7, int(round(1.0 / display_scale))))

        for region in regions:
            centroid = region.get("centroid_xy")
            if not centroid:
                continue

            px = int(round(float(centroid[0]) - x1))
            py = int(round(float(centroid[1]) - y1))
            if not (0 <= px < crop_width and 0 <= py < crop_height):
                continue

            is_largest = region.get("region_id") == largest_id
            color = DOMINANT_COLOR if is_largest else FRAGMENT_COLOR
            radius = largest_radius if is_largest else fragment_radius

            cv2.circle(
                fragment_canvas,
                (px, py),
                radius,
                color,
                thickness=-1,
                lineType=cv2.LINE_AA,
            )

        cv2.rectangle(
            fragment_canvas,
            (0, 0),
            (crop_width - 1, crop_height - 1),
            (125, 130, 140),
            1,
        )

        subtitle = (
            f"Stencil {component['stencil_value']} | "
            f"{len(regions):,} regions | green=largest, blue=other regions"
        )
        tiles.append(make_tile(
            component["name"],
            subtitle,
            fragment_canvas,
        ))

    output_path = VISUALIZATION_DIR / "fragment_distribution.png"
    save_contact_sheet(tiles, output_path)
    return output_path


def make_detail_tile(
    title: str,
    subtitle: str,
    image: np.ndarray | None,
    empty_message: str | None = None,
) -> np.ndarray:
    tile = np.full(
        (DETAIL_TILE_HEIGHT, DETAIL_TILE_WIDTH, 3),
        PANEL_BACKGROUND,
        dtype=np.uint8,
    )

    cv2.putText(
        tile,
        title[:30],
        (8, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        TEXT_COLOR,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        tile,
        subtitle[:36],
        (8, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.34,
        MUTED_TEXT,
        1,
        cv2.LINE_AA,
    )

    if image is not None:
        preview = fit_image(
            image,
            DETAIL_TILE_WIDTH - 12,
            DETAIL_IMAGE_HEIGHT - 8,
            nearest=True,
        )
        y0 = DETAIL_HEADER_HEIGHT + 4
        tile[y0:y0 + preview.shape[0], 6:6 + preview.shape[1]] = preview
    elif empty_message:
        cv2.putText(
            tile,
            empty_message[:29],
            (10, DETAIL_HEADER_HEIGHT + 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            MUTED_TEXT,
            1,
            cv2.LINE_AA,
        )

    cv2.line(
        tile,
        (6, DETAIL_TILE_HEIGHT - 4),
        (DETAIL_TILE_WIDTH - 6, DETAIL_TILE_HEIGHT - 4),
        (70, 78, 88),
        1,
    )
    return tile


def save_detail_sheet(tiles: list[np.ndarray], output_path: Path) -> None:
    rows = max(1, int(math.ceil(len(tiles) / DETAIL_COLUMNS)))
    sheet = np.full(
        (rows * DETAIL_TILE_HEIGHT, DETAIL_COLUMNS * DETAIL_TILE_WIDTH, 3),
        BACKGROUND,
        dtype=np.uint8,
    )

    for index, tile in enumerate(tiles):
        row, column = divmod(index, DETAIL_COLUMNS)
        y = row * DETAIL_TILE_HEIGHT
        x = column * DETAIL_TILE_WIDTH
        sheet[y:y + DETAIL_TILE_HEIGHT, x:x + DETAIL_TILE_WIDTH] = tile

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), sheet):
        raise IOError(f"Could not save region detail sheet: {output_path}")


def generate_component_region_detail_sheets(
    components: list[dict[str, Any]],
    image_shape: tuple[int, int],
) -> list[Path]:
    REGION_DETAIL_DIR.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    for component in components:
        regions = sorted(
            component.get("regions", []),
            key=lambda region: int(region.get("area_pixels", 0)),
            reverse=True,
        )
        mask = read_binary_mask(component["mask_filename"], image_shape)

        if not regions:
            tiles = [make_detail_tile(
                "No reference regions",
                f"Stencil {component['stencil_value']}",
                None,
                "EMPTY MASK",
            )]
        else:
            _, labels, stats, _ = connected_component_data(mask)
            validate_region_records(component, labels, stats)
            selected = regions[:DETAIL_REGIONS_PER_COMPONENT]
            tiles = []

            for region in selected:
                extracted = extract_region_crop(labels, region)
                if extracted is None:
                    raise ValueError(
                        f"Could not reproduce region {region.get('region_id')} "
                        f"for {component['name']}"
                    )

                crop, _ = extracted
                crop = cv2.copyMakeBorder(
                    crop,
                    5, 5, 5, 5,
                    cv2.BORDER_CONSTANT,
                    value=0,
                )
                tiles.append(make_detail_tile(
                    str(region.get("region_id", "region")),
                    f"{int(region['area_pixels']):,} px | "
                    f"{region['bbox_xywh'][2]}x{region['bbox_xywh'][3]}",
                    crop,
                ))

            remaining = len(regions) - len(selected)
            if remaining > 0:
                tiles.append(make_detail_tile(
                    "Additional regions",
                    f"{remaining:,} not shown",
                    None,
                    "See geometry JSON",
                ))

        filename = (
            f"{int(component['stencil_value']):03d}_"
            f"{safe_slug(component['name'])}.png"
        )
        output_path = REGION_DETAIL_DIR / filename
        save_detail_sheet(tiles, output_path)
        outputs.append(output_path)

    return outputs


def rectangles_overlap(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
    gap: int = 6,
) -> bool:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    return not (
        ax2 + gap <= bx1
        or bx2 + gap <= ax1
        or ay2 + gap <= by1
        or by2 + gap <= ay1
    )


def make_label_candidates(
    anchor: tuple[int, int],
    text_size: tuple[int, int],
    image_shape: tuple[int, int],
    radii: tuple[int, ...] = (48, 76, 108, 145, 190, 245),
) -> list[tuple[tuple[int, int, int, int], tuple[int, int]]]:
    image_height, image_width = image_shape
    text_width, text_height = text_size
    padding_x, padding_y = 9, 6
    box_width = text_width + 2 * padding_x
    box_height = text_height + 2 * padding_y
    ax, ay = anchor

    directions = [
        (1, 0), (1, -1), (0, -1), (-1, -1),
        (-1, 0), (-1, 1), (0, 1), (1, 1),
    ]

    candidates = []
    for radius in radii:
        for dx, dy in directions:
            norm = math.sqrt(dx * dx + dy * dy)
            center_x = int(round(ax + dx / norm * radius))
            center_y = int(round(ay + dy / norm * radius))

            x1 = center_x - box_width // 2
            y1 = center_y - box_height // 2
            x2 = x1 + box_width
            y2 = y1 + box_height

            if x1 < 3 or y1 < 3 or x2 >= image_width - 3 or y2 >= image_height - 3:
                continue

            candidates.append(((x1, y1, x2, y2), (center_x, center_y)))

    return candidates


def select_label_positions(
    annotations: list[dict[str, Any]],
    image_shape: tuple[int, int],
) -> list[dict[str, Any]]:
    occupied_labels: list[tuple[int, int, int, int]] = []
    dominant_boxes = [item["bbox"] for item in annotations]
    placed: list[dict[str, Any]] = []

    for item in sorted(
        annotations,
        key=lambda entry: (entry["anchor"][1], entry["anchor"][0], entry["stencil"]),
    ):
        text = str(item["stencil"])
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.68
        thickness = 2
        (text_width, text_height), baseline = cv2.getTextSize(
            text, font, font_scale, thickness
        )
        candidates = make_label_candidates(
            item["anchor"],
            (text_width, text_height + baseline),
            image_shape,
        )

        selected = None
        for avoid_parts in (True, False):
            for rect, center in candidates:
                if any(rectangles_overlap(rect, used, gap=8) for used in occupied_labels):
                    continue
                if avoid_parts and any(
                    rectangles_overlap(rect, part_box, gap=4)
                    for part_box in dominant_boxes
                ):
                    continue
                selected = (rect, center)
                break
            if selected is not None:
                break

        if selected is None:
            for rect, center in candidates:
                if not any(rectangles_overlap(rect, used, gap=3) for used in occupied_labels):
                    selected = (rect, center)
                    break

        if selected is None:
            item = {**item, "label_rect": None, "label_center": None}
        else:
            rect, center = selected
            occupied_labels.append(rect)
            item = {**item, "label_rect": rect, "label_center": center}

        placed.append(item)

    return placed


def draw_label_callout(
    image: np.ndarray,
    annotation: dict[str, Any],
) -> bool:
    rect = annotation.get("label_rect")
    center = annotation.get("label_center")
    if rect is None or center is None:
        return False

    x1, y1, x2, y2 = rect
    anchor_x, anchor_y = annotation["anchor"]
    color = annotation["color"]
    stencil_text = str(annotation["stencil"])

    end_x = min(max(anchor_x, x1), x2)
    end_y = min(max(anchor_y, y1), y2)

    cv2.line(
        image,
        (anchor_x, anchor_y),
        (end_x, end_y),
        color,
        2,
        cv2.LINE_AA,
    )

    cv2.rectangle(image, (x1, y1), (x2, y2), (23, 28, 34), -1)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

    (text_width, text_height), baseline = cv2.getTextSize(
        stencil_text,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        2,
    )
    text_x = x1 + (x2 - x1 - text_width) // 2
    text_y = y1 + (y2 - y1 + text_height - baseline) // 2 + text_height

    cv2.putText(
        image,
        stencil_text,
        (text_x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        TEXT_COLOR,
        2,
        cv2.LINE_AA,
    )

    cv2.circle(
        image,
        (anchor_x, anchor_y),
        5,
        color,
        thickness=-1,
        lineType=cv2.LINE_AA,
    )
    cv2.circle(
        image,
        (anchor_x, anchor_y),
        7,
        (15, 18, 22),
        thickness=1,
        lineType=cv2.LINE_AA,
    )
    return True


def generate_cad_geometry_overlay(
    components: list[dict[str, Any]],
    cad_image: np.ndarray,
) -> tuple[Path, Path, int, list[int]]:
    image_height, image_width = cad_image.shape[:2]
    overlay = cad_image.copy()
    legend = []
    annotations = []

    for component in components:
        stencil = int(component["stencil_value"])
        name = str(component["name"])
        pixel_count = int(component["pixel_count"])
        largest = find_largest_region_record(component)
        color = deterministic_color(stencil)

        if pixel_count == 0 or largest is None:
            legend.append({
                "stencil_value": stencil,
                "name": name,
                "color_bgr": list(color),
                "drawn_region": "none",
                "status": "EMPTY_MASK_NO_REFERENCE_PIXELS",
                "pixel_count": pixel_count,
                "connected_region_count": int(component.get("connected_region_count", 0)),
                "dominant_region_pixels": 0,
                "largest_region_fraction": component.get("largest_region_fraction"),
            })
            continue

        mask = read_binary_mask(
            component["mask_filename"],
            (image_height, image_width),
        )
        count, labels, stats, _ = connected_component_data(mask)
        validate_region_records(component, labels, stats)

        label_id = int(largest["label_id"])
        if label_id <= 0 or label_id >= count:
            raise ValueError(
                f"Invalid dominant label for overlay: {name}"
            )

        x, y, width, height = [int(v) for v in largest["bbox_xywh"]]
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(image_width, x + width)
        y2 = min(image_height, y + height)
        if x2 <= x1 or y2 <= y1:
            continue

        local_region = labels[y1:y2, x1:x2] == label_id
        target = overlay[y1:y2, x1:x2]
        blended = cv2.addWeighted(
            target,
            0.68,
            np.full_like(target, color),
            0.32,
            0,
        )
        target[local_region] = blended[local_region]

        local_binary = local_region.astype(np.uint8) * 255
        contours, _ = cv2.findContours(
            local_binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        for contour in contours:
            contour[:, 0, 0] += x1
            contour[:, 0, 1] += y1

        if contours:
            cv2.drawContours(
                overlay,
                contours,
                -1,
                color,
                thickness=3,
                lineType=cv2.LINE_AA,
            )

        centroid = largest.get("centroid_xy")
        if centroid:
            anchor = (
                int(round(float(centroid[0]))),
                int(round(float(centroid[1]))),
            )
            if 0 <= anchor[0] < image_width and 0 <= anchor[1] < image_height:
                annotations.append({
                    "stencil": stencil,
                    "name": name,
                    "anchor": anchor,
                    "bbox": (x1, y1, x2, y2),
                    "color": color,
                })

        legend.append({
            "stencil_value": stencil,
            "name": name,
            "color_bgr": list(color),
            "drawn_region": "dominant_region_only",
            "status": "DOMINANT_REGION_DRAWN",
            "pixel_count": pixel_count,
            "connected_region_count": int(component.get("connected_region_count", 0)),
            "dominant_region_pixels": int(largest["area_pixels"]),
            "largest_region_fraction": component.get("largest_region_fraction"),
        })

    placed_annotations = select_label_positions(
        annotations,
        (image_height, image_width),
    )
    labels_drawn = 0
    labels_unplaced = []

    for annotation in placed_annotations:
        if draw_label_callout(overlay, annotation):
            labels_drawn += 1
        else:
            labels_unplaced.append(annotation["stencil"])

    banner_height = 68
    canvas = np.zeros((image_height + banner_height, image_width, 3), dtype=np.uint8)
    canvas[:banner_height] = (23, 28, 34)
    canvas[banner_height:] = overlay

    cv2.putText(
        canvas,
        "CAD GEOMETRY OVERLAY - DOMINANT REGIONS ONLY",
        (24, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        TEXT_COLOR,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Labels are JSON stencil values; fragmented secondary regions are not shown.",
        (24, 51),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        MUTED_TEXT,
        1,
        cv2.LINE_AA,
    )

    output_path = VISUALIZATION_DIR / "cad_geometry_overlay.png"
    legend_path = VISUALIZATION_DIR / "overlay_legend.json"

    if not cv2.imwrite(str(output_path), canvas):
        raise IOError(f"Could not save CAD geometry overlay: {output_path}")

    with legend_path.open("w", encoding="utf-8") as file:
        json.dump(legend, file, indent=4)

    return output_path, legend_path, labels_drawn, labels_unplaced


def main() -> int:
    print("\n" + "=" * 68)
    print("CAD GEOMETRY VISUALIZATION")
    print("=" * 68)

    geometry_data = read_json(GEOMETRY_PATH)
    components = validate_component_records(geometry_data)
    cad_image = read_color_image(CAD_IMAGE_PATH, "CAD reference image")
    image_shape = cad_image.shape[:2]

    VISUALIZATION_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Project: {geometry_data.get('project_id', PROJECT_ID)}")
    print(f"Components: {len(components)}")
    print(f"CAD image: {cad_image.shape}")
    print(f"Output: {VISUALIZATION_DIR}")

    print("\nChecking component masks...")
    for component in components:
        mask = read_binary_mask(component["mask_filename"], image_shape)
        actual_pixels = int(np.count_nonzero(mask))
        expected_pixels = int(component["pixel_count"])

        if actual_pixels != expected_pixels:
            raise ValueError(
                f"Pixel-count mismatch for {component['name']}: "
                f"geometry={expected_pixels}, mask={actual_pixels}"
            )

    print("All component masks passed dimensions and pixel-count checks.")

    outputs: list[Path] = []

    print("\nGenerating component contact sheet...")
    outputs.append(generate_component_contact_sheet(components, image_shape))

    print("Generating dominant-region sheet...")
    outputs.append(generate_dominant_regions_sheet(components, image_shape))

    print("Generating fragment-distribution sheet...")
    outputs.append(generate_fragment_distribution_sheet(components, image_shape))

    print("Generating enlarged per-component region detail sheets...")
    detail_outputs = generate_component_region_detail_sheets(components, image_shape)
    outputs.extend(detail_outputs)

    print("Generating CAD geometry overlay and complete legend...")
    overlay_path, legend_path, labels_drawn, labels_unplaced = (
        generate_cad_geometry_overlay(components, cad_image)
    )
    outputs.extend([overlay_path, legend_path])

    summary_path = VISUALIZATION_DIR / "visualization_summary.json"
    outputs.append(summary_path)
    summary = {
        "project_id": geometry_data.get("project_id", PROJECT_ID),
        "total_components": len(components),
        "legend_entries": len(components),
        "empty_masks": sum(int(item["pixel_count"]) == 0 for item in components),
        "component_region_detail_sheets": len(detail_outputs),
        "regions_per_detail_sheet_limit": DETAIL_REGIONS_PER_COMPONENT,
        "overlay_labels_drawn": labels_drawn,
        "overlay_labels_unplaced": labels_unplaced,
        "outputs": [display_path(path) for path in outputs],
        "notes": [
            "Dominant-region views show only the largest connected region per component.",
            "Fragment-distribution markers are plotted in source crop coordinates and resized once with the canvas.",
            "Per-component detail sheets show the largest regions only; all regions remain in component_geometry.json.",
            "Empty masks remain in the overlay legend with an explicit status.",
            "This script generates 2D diagnostics, not complete 3D component geometry or inspection results."
        ],
    }
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 68)
    print("VISUALIZATION COMPLETED")
    print("=" * 68)
    print(f"Components: {len(components)}")
    print(f"Legend entries: {len(components)}")
    print(f"Empty masks: {summary['empty_masks']}")
    print(f"Per-component detail sheets: {len(detail_outputs)}")
    print(f"Overlay labels drawn: {labels_drawn}")
    print(f"Overlay labels unplaced: {len(labels_unplaced)}")

    for path in outputs:
        print(display_path(path))

    print("\nImportant: CAD overlay displays dominant visible regions only.")
    print("It is not a complete component reconstruction or inspection result.")
    print("=" * 68)

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
