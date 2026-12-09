
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


SUPPORTED_IMAGE_FORMATS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
}


@dataclass
class PhysicalCapture:
    capture_id: str
    filename: str
    path: Path
    image: np.ndarray


@dataclass
class ProjectInputs:
    project_id: str

    cad_image: np.ndarray
    mask_image: np.ndarray
    part_map: Any

    captures: list[PhysicalCapture]

    source_paths: dict[str, Path]


def require_file(path: Path, description: str) -> Path:

    if not path.exists():
        raise FileNotFoundError(
            f"{description} not found: {path}"
        )

    if not path.is_file():
        raise ValueError(
            f"{description} is not a file: {path}"
        )

    return path


def load_color_image(
    path: Path,
    description: str
) -> np.ndarray:

    image = cv2.imread(
        str(path),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError(
            f"Could not decode {description}: {path}"
        )

    return image


def load_mask(path: Path) -> np.ndarray:

    mask = cv2.imread(
        str(path),
        cv2.IMREAD_UNCHANGED
    )

    if mask is None:
        raise ValueError(
            f"Could not decode segmentation mask: {path}"
        )

    return mask


def load_json(path: Path) -> Any:

    try:
        with open(
            path,
            "r",
            encoding="utf-8-sig"
        ) as file:
            return json.load(file)

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in {path}: {error}"
        ) from error


def find_capture_files(
    project_dir: Path
) -> list[Path]:

    capture_paths = []

    primary_capture = project_dir / "BG_00.png"

    if primary_capture.is_file():
        capture_paths.append(primary_capture)

    captures_dir = project_dir / "captures"

    if captures_dir.is_dir():

        for path in captures_dir.rglob("*"):

            if (
                path.is_file()
                and path.suffix.lower()
                in SUPPORTED_IMAGE_FORMATS
            ):
                capture_paths.append(path)

    unique_paths = sorted(
        {path.resolve() for path in capture_paths}
    )

    return unique_paths


def load_project(
    project_dir: str | Path,
    cad_filename: str = "FG_00.png",
    mask_filename: str = "Mask_00_00.bmp",
    json_filename: str = "0000.json",
) -> ProjectInputs:

    root = Path(project_dir).expanduser().resolve()

    if not root.is_dir():
        raise FileNotFoundError(
            f"Project directory not found: {root}"
        )

    cad_path = require_file(
        root / cad_filename,
        "CAD image"
    )

    mask_path = require_file(
        root / mask_filename,
        "Segmentation mask"
    )

    json_path = require_file(
        root / json_filename,
        "Component mapping JSON"
    )

    cad_image = load_color_image(
        cad_path,
        "CAD image"
    )

    mask_image = load_mask(mask_path)

    part_map = load_json(json_path)

    capture_paths = find_capture_files(root)

    if not capture_paths:
        raise FileNotFoundError(
            "No physical photographs found. "
            "Add BG_00.png or place photographs "
            "inside the captures directory."
        )

    captures = []

    for index, path in enumerate(
        capture_paths,
        start=1
    ):

        image = load_color_image(
            path,
            f"Physical capture {path.name}"
        )

        captures.append(
            PhysicalCapture(
                capture_id=f"capture_{index:03d}",
                filename=path.name,
                path=path,
                image=image
            )
        )

    return ProjectInputs(
        project_id=root.name,

        cad_image=cad_image,
        mask_image=mask_image,
        part_map=part_map,

        captures=captures,

        source_paths={
            "cad": cad_path,
            "mask": mask_path,
            "json": json_path,
        }
    )


if __name__ == "__main__":

    project_root = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "input"
        / "sample_001"
    )

    project = load_project(project_root)

    print("\n" + "=" * 50)
    print("PROJECT INPUT LOADING")
    print("=" * 50)

    print(f"\nProject ID: {project.project_id}")

    print("\nREFERENCE FILES")

    print(
        f"CAD image: {project.cad_image.shape}"
    )

    print(
        f"Mask image: {project.mask_image.shape}"
    )

    print(
        f"Mask dtype: {project.mask_image.dtype}"
    )

    print(
        f"JSON type: {type(project.part_map).__name__}"
    )

    print("\nPHYSICAL CAPTURES")

    print(f"Total captures: {len(project.captures)}")

    for capture in project.captures:

        print(
            f"{capture.capture_id} | "
            f"{capture.filename} | "
            f"{capture.image.shape}"
        )

    print("\n" + "=" * 50)
    print("INPUT LOADING COMPLETED")
    print("=" * 50)
