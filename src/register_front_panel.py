from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "data" / "input" / "sample_001"
OUTPUT_DIR = ROOT / "data" / "output" / "sample_001" / "registration" / "front_panel"

CAD_PATH = SAMPLE_DIR / "FG_00.png"
PHYSICAL_PATH = SAMPLE_DIR / "BG_00.png"
MASK_PATH = SAMPLE_DIR / "Mask_00_00.bmp"

CORNER_NAMES = ["top_left", "top_right", "bottom_right", "bottom_left"]
MAX_DISPLAY_WIDTH = 1200
MAX_DISPLAY_HEIGHT = 820


def read_image(path: Path, flags: int) -> np.ndarray:
    image = cv2.imread(str(path), flags)
    if image is None:
        raise FileNotFoundError(f"Could not read: {path}")
    return image


def save_image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write: {path}")


def collect_points(image: np.ndarray, window_name: str) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(MAX_DISPLAY_WIDTH / width, MAX_DISPLAY_HEIGHT / height, 1.0)
    display_width = max(1, int(round(width * scale)))
    display_height = max(1, int(round(height * scale)))
    sx, sy = display_width / width, display_height / height
    points: list[tuple[float, float]] = []

    def render() -> np.ndarray:
        canvas = cv2.resize(image, (display_width, display_height), interpolation=cv2.INTER_AREA)
        for index, (px, py) in enumerate(points):
            dx, dy = int(round(px * sx)), int(round(py * sy))
            cv2.circle(canvas, (dx, dy), 8, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(
                canvas, str(index + 1), (dx + 10, dy - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA,
            )
        instructions = [
            "Click the FOUR corners of the FRONT FACE, not the top/back of the box.",
            f"Order: 1 TL, 2 TR, 3 BR, 4 BL   |   Selected: {len(points)}/4   |   U=undo, Enter=accept",
        ]
        cv2.rectangle(canvas, (0, 0), (display_width, 58), (0, 0, 0), -1)
        cv2.putText(canvas, instructions[0], (10, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.53, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, instructions[1], (10, 47), cv2.FONT_HERSHEY_SIMPLEX,
                    0.53, (255, 255, 255), 1, cv2.LINE_AA)
        return canvas

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            original_x = min(max(x / sx, 0.0), width - 1.0)
            original_y = min(max(y / sy, 0.0), height - 1.0)
            points.append((float(original_x), float(original_y)))

    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_name, on_mouse)
    try:
        while True:
            cv2.imshow(window_name, render())
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 10) and len(points) == 4:
                break
            if key in (ord("u"), 8, 127) and points:
                points.pop()
            if key == 27:
                raise RuntimeError("Registration cancelled by user.")
    finally:
        cv2.destroyWindow(window_name)

    return np.asarray(points, dtype=np.float32)


def polygon_area(points: np.ndarray) -> float:
    x = points[:, 0]
    y = points[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def validate_quad(points: np.ndarray, label: str, image_shape: tuple[int, ...]) -> None:
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError(f"{label} must contain four finite (x, y) points.")
    contour = np.round(points).astype(np.int32).reshape(-1, 1, 2)
    if not cv2.isContourConvex(contour):
        raise ValueError(
            f"{label} points do not form a convex quadrilateral. Re-select in order TL, TR, BR, BL."
        )
    area = polygon_area(points)
    height, width = image_shape[:2]
    if area < 0.01 * width * height:
        raise ValueError(f"{label} quadrilateral is too small ({area:.0f} px^2).")
    if np.any(points[:, 0] < 0) or np.any(points[:, 0] >= width):
        raise ValueError(f"{label} contains an x-coordinate outside the image.")
    if np.any(points[:, 1] < 0) or np.any(points[:, 1] >= height):
        raise ValueError(f"{label} contains a y-coordinate outside the image.")


def draw_points(image: np.ndarray, points: np.ndarray, output_path: Path) -> None:
    marked = image.copy()
    for index, ((x, y), name) in enumerate(zip(points, CORNER_NAMES), start=1):
        px, py = int(round(x)), int(round(y))
        cv2.circle(marked, (px, py), 13, (0, 0, 255), 3, cv2.LINE_AA)
        cv2.putText(marked, f"{index} {name}", (px + 15, py - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
    save_image(output_path, marked)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cad = read_image(CAD_PATH, cv2.IMREAD_COLOR)
    physical = read_image(PHYSICAL_PATH, cv2.IMREAD_COLOR)
    source_mask = read_image(MASK_PATH, cv2.IMREAD_UNCHANGED)

    if source_mask.ndim == 2:
        stencil_image = source_mask
        active_channel = 0
    elif source_mask.ndim == 3 and source_mask.shape[2] >= 3:
        stencil_image = source_mask[:, :, 2]
        active_channel = 2
    else:
        raise ValueError(f"Unsupported CAD mask shape: {source_mask.shape}")

    if cad.shape[:2] != stencil_image.shape[:2]:
        raise ValueError("FG_00.png and Mask_00_00.bmp dimensions do not match.")

    print("CAD image: click the FOUR corners of the flat FRONT FACE.")
    print("Order: 1 top-left, 2 top-right, 3 bottom-right, 4 bottom-left.")
    print("Do NOT click any bolts, washers, top-surface corners, or rear-wall features.")
    cad_points = collect_points(cad, "CAD - select front-panel corners")

    print("Physical image: click the SAME FOUR front-face corners in the SAME order.")
    physical_points = collect_points(physical, "PHYSICAL - select matching front-panel corners")

    validate_quad(cad_points, "CAD", cad.shape)
    validate_quad(physical_points, "Physical", physical.shape)

    H = cv2.getPerspectiveTransform(cad_points.astype(np.float32), physical_points.astype(np.float32))
    if H is None or H.shape != (3, 3) or not np.isfinite(H).all():
        raise RuntimeError("Could not calculate a finite 3x3 homography.")

    projected_corners = cv2.perspectiveTransform(cad_points.reshape(-1, 1, 2), H).reshape(-1, 2)
    fit_errors = np.linalg.norm(projected_corners - physical_points, axis=1)

    target_h, target_w = physical.shape[:2]
    warped_cad = cv2.warpPerspective(cad, H, (target_w, target_h), flags=cv2.INTER_LINEAR)
    warped_labels = cv2.warpPerspective(
        stencil_image, H, (target_w, target_h), flags=cv2.INTER_NEAREST,
    )

    target_polygon = np.round(physical_points).astype(np.int32)
    target_panel_mask = np.zeros((target_h, target_w), dtype=np.uint8)
    cv2.fillConvexPoly(target_panel_mask, target_polygon, 255)

    overlay = physical.copy()
    blended = cv2.addWeighted(physical, 0.55, warped_cad, 0.45, 0)
    panel_pixels = target_panel_mask > 0
    overlay[panel_pixels] = blended[panel_pixels]
    cv2.polylines(overlay, [target_polygon.reshape(-1, 1, 2)], True, (0, 255, 255), 4, cv2.LINE_AA)

    registered_front_labels = warped_labels.copy()
    registered_front_labels[~panel_pixels] = 0

    cad_landmarks_path = OUTPUT_DIR / "cad_landmarks.png"
    physical_landmarks_path = OUTPUT_DIR / "physical_landmarks.png"
    overlay_path = OUTPUT_DIR / "registration_overlay.png"
    registered_mask_path = OUTPUT_DIR / "registered_cad_mask.png"
    labels_path = OUTPUT_DIR / "registered_front_panel_stencil_labels.png"
    matrix_path = OUTPUT_DIR / "homography.json"

    draw_points(cad, cad_points, cad_landmarks_path)
    draw_points(physical, physical_points, physical_landmarks_path)
    save_image(overlay_path, overlay)
    save_image(registered_mask_path, (registered_front_labels > 0).astype(np.uint8) * 255)
    save_image(labels_path, registered_front_labels)

    report = {
        "source_cad": str(CAD_PATH),
        "target_physical": str(PHYSICAL_PATH),
        "source_mask": str(MASK_PATH),
        "direction": "CAD image coordinates -> physical image coordinates",
        "cad_image_size_wh": [int(cad.shape[1]), int(cad.shape[0])],
        "physical_image_size_wh": [int(physical.shape[1]), int(physical.shape[0])],
        "active_mask_channel_index": active_channel,
        "registration_method": "four-corner planar homography",
        "corner_order": CORNER_NAMES,
        "fit_point_count": 4,
        "validation_point_count": 0,
        "cad_points_xy": cad_points.tolist(),
        "physical_points_xy": physical_points.tolist(),
        "homography_3x3": H.tolist(),
        "fit_corner_reprojection_errors_px": fit_errors.tolist(),
        "validation_errors_px": [],
        "validation_mean_error_px": None,
        "validation_max_error_px": None,
        "validation_status": "VISUAL_REVIEW_REQUIRED_NO_INDEPENDENT_HOLDOUT",
        "registration_scope": "front-facing planar panel only",
        "cad_front_panel_polygon_xy": cad_points.tolist(),
        "physical_front_panel_polygon_xy": physical_points.tolist(),
        "outputs": {
            "overlay": str(overlay_path),
            "registered_cad_mask": str(registered_mask_path),
            "registered_front_panel_stencil_labels": str(labels_path),
            "cad_landmarks": str(cad_landmarks_path),
            "physical_landmarks": str(physical_landmarks_path),
        },
        "note": (
            "The four panel corners are fitting points, so their reprojection errors are not an independent "
            "validation metric. Accept only after visually checking the complete front-panel boundary overlay. "
            "This transform must not be used for top, rear, or side planes."
        ),
    }
    matrix_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nFRONT-PANEL REGISTRATION CREATED")
    print("Homography:", matrix_path)
    print("Overlay:", overlay_path)
    print("Corner fitting residuals (px):", [round(float(v), 4) for v in fit_errors])
    print("IMPORTANT: there is no independent hold-out check. Inspect the full front-panel boundary overlay.")


if __name__ == "__main__":
    main()
