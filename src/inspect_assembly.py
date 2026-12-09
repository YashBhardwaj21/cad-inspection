from __future__ import annotations

import argparse
import base64
import json
import math
import html
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "data" / "input" / "sample_001"
REFERENCE_PATH = SAMPLE_DIR / "BG_00.png"
OUTPUT_DIR = ROOT / "data" / "output" / "sample_001" / "final_inspection"

DEFAULT_TEST_IMAGES = (
    "BG_00_TestImage.png",
    "BG_00_TestImage2.png",
    "BG_00_TestImage3.png",
)

ASSEMBLIES = [
    {"name": "top_left", "center_xy": (1534, 1084),
     "washer": "large_washer_4", "hex_head": "hex_nut_BRep_1.017"},
    {"name": "top_right", "center_xy": (2818, 1035),
     "washer": "large_washer_1", "hex_head": "hex_nut_BRep_1.021"},
    {"name": "bottom_right", "center_xy": (2693, 1982),
     "washer": "large_washer_3", "hex_head": "hex_nut_BRep_1.019"},
    {"name": "bottom_left", "center_xy": (1633, 2048),
     "washer": "large_washer_5", "hex_head": "hex_nut_BRep_1.018"},
    {"name": "center", "center_xy": (2178, 1582),
     "washer": "large_washer_2", "hex_head": "hex_nut_BRep_1.020"},
]

PATCH_RADIUS = 160
HEX_RADIUS = 78
WASHER_INNER_RADIUS = 86
WASHER_OUTER_RADIUS = 145
MATCH_HALF_SIZE = 110
MATCH_SEARCH_MARGIN = 50

UNCHANGED_MAD_MAX = 2.0
UNCHANGED_SSIM_MIN = 0.985
ABSENT_STD_RATIO_MAX = 0.25
ABSENT_EDGE_RATIO_MAX = 0.25
ABSENT_MAD_MIN = 8.0
MODIFIED_MAD_MIN = 4.0
MODIFIED_SSIM_MAX = 0.95
DISPLACED_MATCH_MIN = 0.65
DISPLACED_OFFSET_MIN = 8.0


def read_bgr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def safe_name(path: Path) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in path.stem)


def ssim_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    mu_a = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b, (11, 11), 1.5)
    mu_a2, mu_b2, mu_ab = mu_a * mu_a, mu_b * mu_b, mu_a * mu_b
    sigma_a2 = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu_a2
    sigma_b2 = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu_b2
    sigma_ab = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_ab
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return ((2 * mu_ab + c1) * (2 * sigma_ab + c2)) / (
        (mu_a2 + mu_b2 + c1) * (sigma_a2 + sigma_b2 + c2) + 1e-8
    )


def make_region_masks(size: int = PATCH_RADIUS * 2) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.ogrid[:size, :size]
    c = size // 2
    radius = np.sqrt((xx - c) ** 2 + (yy - c) ** 2)
    hex_region = radius <= HEX_RADIUS
    washer_region = (radius >= WASHER_INNER_RADIUS) & (radius <= WASHER_OUTER_RADIUS)
    return hex_region, washer_region


def crop_at(image: np.ndarray, center: tuple[int, int], radius: int) -> np.ndarray:
    cx, cy = center
    h, w = image.shape[:2]
    x1, y1, x2, y2 = cx - radius, cy - radius, cx + radius, cy + radius
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        raise ValueError(f"ROI around {center} extends outside the image. Check image framing.")
    return image[y1:y2, x1:x2].copy()


def metrics_for_region(reference_gray: np.ndarray, test_gray: np.ndarray,
                       region_mask: np.ndarray) -> dict[str, float]:
    ref_edges = cv2.Canny(cv2.GaussianBlur(reference_gray, (5, 5), 0), 40, 120)
    test_edges = cv2.Canny(cv2.GaussianBlur(test_gray, (5, 5), 0), 40, 120)
    ref_values = reference_gray[region_mask]
    test_values = test_gray[region_mask]
    ref_edge_density = float(np.mean(ref_edges[region_mask] > 0))
    test_edge_density = float(np.mean(test_edges[region_mask] > 0))
    mad = float(np.mean(cv2.absdiff(reference_gray, test_gray)[region_mask]))
    ssim = float(np.mean(ssim_map(reference_gray, test_gray)[region_mask]))
    ref_std = float(np.std(ref_values))
    test_std = float(np.std(test_values))
    std_ratio = test_std / max(ref_std, 1e-6)
    edge_ratio = test_edge_density / max(ref_edge_density, 0.002)
    return {
        "mean_absolute_difference": round(mad, 3),
        "ssim": round(ssim, 4),
        "reference_std": round(ref_std, 3),
        "test_std": round(test_std, 3),
        "std_ratio": round(std_ratio, 4),
        "reference_edge_density": round(ref_edge_density, 5),
        "test_edge_density": round(test_edge_density, 5),
        "edge_density_ratio": round(edge_ratio, 4),
    }


def classify_component(metrics: dict[str, float]) -> str:
    mad = metrics["mean_absolute_difference"]
    ssim = metrics["ssim"]
    std_ratio = metrics["std_ratio"]
    edge_ratio = metrics["edge_density_ratio"]

    if mad <= UNCHANGED_MAD_MAX and ssim >= UNCHANGED_SSIM_MIN:
        return "PRESENT"
    if (mad >= ABSENT_MAD_MIN and std_ratio <= ABSENT_STD_RATIO_MAX
            and edge_ratio <= ABSENT_EDGE_RATIO_MAX):
        return "ABSENT"
    if mad >= MODIFIED_MAD_MIN or ssim <= MODIFIED_SSIM_MAX:
        return "MODIFIED"
    return "UNCERTAIN"


def estimate_translation(reference_gray: np.ndarray, test_gray: np.ndarray,
                         center: tuple[int, int]) -> dict[str, Any]:
    cx, cy = center
    r, margin = MATCH_HALF_SIZE, MATCH_SEARCH_MARGIN
    ref = crop_at(reference_gray, center, r)
    search = crop_at(test_gray, center, r + margin)

    ref_edges = cv2.Canny(cv2.GaussianBlur(ref, (5, 5), 0), 40, 120)
    search_edges = cv2.Canny(cv2.GaussianBlur(search, (5, 5), 0), 40, 120)
    response = cv2.matchTemplate(search_edges, ref_edges, cv2.TM_CCOEFF_NORMED)
    _min_val, max_val, _min_loc, max_loc = cv2.minMaxLoc(response)
    dx = int(max_loc[0] - margin)
    dy = int(max_loc[1] - margin)
    magnitude = float(math.hypot(dx, dy))
    displaced = bool(max_val >= DISPLACED_MATCH_MIN and magnitude >= DISPLACED_OFFSET_MIN)
    return {
        "match_score": round(float(max_val), 4),
        "best_offset_xy": [dx, dy],
        "offset_magnitude_px": round(magnitude, 2),
        "displaced_candidate": displaced,
    }


def combine_status(washer_status: str, hex_status: str, translation: dict[str, Any]) -> tuple[str, str]:
    if translation["displaced_candidate"]:
        return "PRESENT_DISPLACED_CANDIDATE", "Reference fastener texture matches at a shifted location."
    if washer_status == "ABSENT" and hex_status == "ABSENT":
        return "ABSENT", "Both washer-annulus and hex-head regions lost their expected structure."
    if washer_status == "PRESENT" and hex_status == "PRESENT":
        return "PRESENT", "Both washer and hex-head regions match the golden reference."
    if washer_status == "MODIFIED" or hex_status == "MODIFIED":
        return "MODIFIED", "One or both component regions changed but are not featureless."
    if washer_status == "ABSENT" or hex_status == "ABSENT":
        return "MODIFIED", "Only one of the two fastener components appears absent."
    return "UNCERTAIN", "Image evidence is insufficient for a reliable decision."


def draw_results(test: np.ndarray, records: list[dict[str, Any]]) -> np.ndarray:
    out = test.copy()
    color_map = {
        "PRESENT": (0, 190, 0),
        "ABSENT": (0, 0, 255),
        "MODIFIED": (0, 165, 255),
        "PRESENT_DISPLACED_CANDIDATE": (255, 120, 0),
        "UNCERTAIN": (0, 220, 255),
    }
    for item in records:
        cx, cy = item["center_xy"]
        color = color_map.get(item["status"], (255, 255, 255))
        cv2.circle(out, (cx, cy), WASHER_OUTER_RADIUS, color, 3, cv2.LINE_AA)
        cv2.drawMarker(out, (cx, cy), color, cv2.MARKER_CROSS, 24, 2, cv2.LINE_AA)
        text = f"{item['assembly']}: {item['status']}"
        y = max(28, cy - WASHER_OUTER_RADIUS - 12)
        cv2.putText(out, text, (max(8, cx - 150), y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, text, (max(8, cx - 150), y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, color, 2, cv2.LINE_AA)
    return out


def build_contact_sheet(reference: np.ndarray, test: np.ndarray,
                        assembly_records: list[dict[str, Any]], out_path: Path) -> None:
    cell_w, cell_h = 640, 340
    columns, rows = 2, 3
    sheet = np.full((rows * cell_h, columns * cell_w, 3), 245, dtype=np.uint8)
    for index, record in enumerate(assembly_records):
        row, col = divmod(index, columns)
        cx, cy = record["center_xy"]
        ref_crop = crop_at(reference, (cx, cy), PATCH_RADIUS)
        test_crop = crop_at(test, (cx, cy), PATCH_RADIUS)
        pair = np.hstack([ref_crop, test_crop])
        pair = cv2.resize(pair, (cell_w - 16, cell_h - 46), interpolation=cv2.INTER_AREA)
        x0, y0 = col * cell_w + 8, row * cell_h + 38
        sheet[y0:y0 + pair.shape[0], x0:x0 + pair.shape[1]] = pair
        label = f"{record['assembly']} | {record['status']} | left=reference right=test"
        cv2.putText(sheet, label, (col * cell_w + 8, row * cell_h + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 2, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet)


def image_uri(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def status_css(status: str) -> str:
    if status == "PRESENT":
        return "present"
    if status == "ABSENT":
        return "absent"
    if status == "MODIFIED":
        return "modified"
    if status == "PRESENT_DISPLACED_CANDIDATE":
        return "displaced"
    return "uncertain"


def display_status(status: str) -> str:
    return "DISPLACED?" if status == "PRESENT_DISPLACED_CANDIDATE" else status


def write_report(path: Path, results: dict[str, Any]) -> None:
    overview_rows = []
    detail_sections = []

    for test_result in results["test_images"]:
        by_name = {item["assembly"]: item for item in test_result["assemblies"]}
        cells = []
        for assembly in ASSEMBLIES:
            item = by_name[assembly["name"]]
            status = item["status"]
            cells.append(
                f"<td class='status {status_css(status)}'>{html.escape(display_status(status))}</td>"
            )
        summary = test_result["summary"]
        overview_rows.append(
            "<tr>"
            f"<th>{html.escape(test_result['test_image_name'])}</th>"
            + "".join(cells)
            + f"<td class='counts'>P {summary['present']} &nbsp; A {summary['absent']} &nbsp; "
              f"M {summary['modified']} &nbsp; U {summary['uncertain']}</td>"
            + "</tr>"
        )

        detail_rows = []
        for item in test_result["assemblies"]:
            detail_rows.append(
                "<tr>"
                f"<td>{html.escape(item['assembly'])}</td>"
                f"<td class='status {status_css(item['status'])}'>{html.escape(display_status(item['status']))}</td>"
                f"<td>{html.escape(item['washer']['status'])}</td>"
                f"<td>{html.escape(item['hex_head']['status'])}</td>"
                f"<td>{item['washer']['metrics']['mean_absolute_difference']:.2f}</td>"
                f"<td>{item['hex_head']['metrics']['mean_absolute_difference']:.2f}</td>"
                f"<td>{item['translation']['match_score']:.3f}</td>"
                "</tr>"
            )
        overlay_rel = Path(test_result["overlay_path"]).relative_to(path.parent).as_posix()
        contact_rel = Path(test_result["contact_sheet_path"]).relative_to(path.parent).as_posix()
        detail_sections.append(
            f"<section><h2>{html.escape(test_result['test_image_name'])}</h2>"
            f"<p class='counts'>Present: {summary['present']} &nbsp; | &nbsp; Absent: {summary['absent']} "
            f"&nbsp; | &nbsp; Modified: {summary['modified']} &nbsp; | &nbsp; "
            f"Uncertain: {summary['uncertain']}</p>"
            "<div class='table-wrap'><table><thead><tr>"
            "<th>Assembly</th><th>Decision</th><th>Washer</th><th>Hex head</th>"
            "<th>Washer MAD</th><th>Hex MAD</th><th>Match</th>"
            "</tr></thead><tbody>" + "".join(detail_rows) + "</tbody></table></div>"
            "<div class='images'>"
            f"<figure><figcaption>Annotated test image</figcaption><img src='{html.escape(overlay_rel)}'></figure>"
            f"<figure><figcaption>Golden reference (left) vs test (right)</figcaption><img src='{html.escape(contact_rel)}'></figure>"
            "</div></section>"
        )

    overview = (
        "<div class='table-wrap'><table class='overview'><thead><tr>"
        "<th>Test image</th><th>Top-left</th><th>Top-right</th><th>Bottom-right</th>"
        "<th>Bottom-left</th><th>Centre</th><th>Count</th>"
        "</tr></thead><tbody>" + "".join(overview_rows) + "</tbody></table></div>"
    )
    html_doc = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Assembly Inspection — Three Test Images</title>
<style>
:root{color-scheme:light}*{box-sizing:border-box}body{font:14px/1.45 Arial,Helvetica,sans-serif;margin:28px auto;padding:0 18px;max-width:1500px;color:#20242a;background:#f7f8fa}
h1{font-size:25px;margin:0 0 6px}h2{font-size:20px;margin:30px 0 8px}p{color:#555}.note{background:#fff;border:1px solid #ddd;border-left:4px solid #777;padding:12px 15px;margin:18px 0}
.table-wrap{overflow-x:auto;background:#fff;border:1px solid #ddd;border-radius:8px;margin:12px 0 22px}table{border-collapse:collapse;width:100%;min-width:850px}th,td{border-bottom:1px solid #e5e7eb;padding:10px 11px;text-align:left;white-space:nowrap}thead th{background:#eef0f3;font-weight:700}tbody tr:last-child td,tbody tr:last-child th{border-bottom:0}.overview th:first-child{min-width:210px}
.status{font-weight:700}.present{color:#176b38;background:#e9f6ed}.absent{color:#a32020;background:#fdecec}.modified{color:#8a5400;background:#fff3d9}.displaced{color:#165c91;background:#e8f3fb}.uncertain{color:#66520a;background:#fff9d8}.counts{font-weight:600;color:#444}
section{background:#fff;border:1px solid #ddd;border-radius:9px;padding:14px 16px;margin:24px 0}.images{display:grid;grid-template-columns:1fr 1fr;gap:16px}figure{margin:0;min-width:0}figcaption{font-weight:700;margin:4px 0 8px}img{display:block;width:100%;height:auto;border:1px solid #ddd;border-radius:5px}.legend{display:flex;flex-wrap:wrap;gap:12px;margin:14px 0}.legend span{padding:5px 9px;border-radius:4px;font-weight:700}
@media(max-width:850px){.images{grid-template-columns:1fr}body{margin:12px auto}}
</style></head><body>
<h1>Front-panel fastener inspection</h1>
<p>Consolidated comparison of all three test images against the golden reference <b>BG_00.png</b>.</p>
<div class="note"><b>Scope:</b> Five visible front-panel fastener assemblies. The test images must retain the same camera viewpoint and framing as the golden reference. <b>MODIFIED</b> indicates changed appearance and is not automatically a defect diagnosis. <b>DISPLACED?</b> is a candidate requiring review.</div>
<div class="legend"><span class="present">PRESENT</span><span class="absent">ABSENT</span><span class="modified">MODIFIED</span><span class="displaced">DISPLACED?</span><span class="uncertain">UNCERTAIN</span></div>
<h2>All test images — comparison</h2>
""" + overview + "\n<h2>Per-image evidence</h2>\n" + "\n".join(detail_sections) + "\n</body></html>"
    path.write_text(html_doc, encoding="utf-8")


def process_one(reference: np.ndarray, test_path: Path, output_dir: Path) -> dict[str, Any]:
    test = read_bgr(test_path)
    if test.shape[:2] != reference.shape[:2]:
        raise ValueError(
            f"{test_path.name}: image size {test.shape[:2]} differs from golden reference {reference.shape[:2]}. "
            "This one-file comparator expects the same camera framing and resolution."
        )

    ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    test_gray = cv2.cvtColor(test, cv2.COLOR_BGR2GRAY)
    hex_mask, washer_mask = make_region_masks()

    assembly_records: list[dict[str, Any]] = []
    for assembly in ASSEMBLIES:
        center = tuple(map(int, assembly["center_xy"]))
        ref_crop = crop_at(ref_gray, center, PATCH_RADIUS)
        test_crop = crop_at(test_gray, center, PATCH_RADIUS)

        washer_metrics = metrics_for_region(ref_crop, test_crop, washer_mask)
        hex_metrics = metrics_for_region(ref_crop, test_crop, hex_mask)
        washer_status = classify_component(washer_metrics)
        hex_status = classify_component(hex_metrics)
        translation = estimate_translation(ref_gray, test_gray, center)
        status, rationale = combine_status(washer_status, hex_status, translation)

        assembly_records.append({
            "assembly": assembly["name"],
            "center_xy": list(center),
            "status": status,
            "rationale": rationale,
            "washer": {"name": assembly["washer"], "status": washer_status, "metrics": washer_metrics},
            "hex_head": {"name": assembly["hex_head"], "status": hex_status, "metrics": hex_metrics},
            "translation": translation,
        })

    overlay = draw_results(test, assembly_records)
    stem = safe_name(test_path)
    overlay_path = output_dir / "overlays" / f"{stem}_overlay.png"
    contact_path = output_dir / "contact_sheets" / f"{stem}_contact_sheet.png"
    overlay_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(overlay_path), overlay)
    build_contact_sheet(reference, test, assembly_records, contact_path)

    summary = {
        "assemblies_inspected": len(assembly_records),
        "present": sum(x["status"] == "PRESENT" for x in assembly_records),
        "absent": sum(x["status"] == "ABSENT" for x in assembly_records),
        "modified": sum(x["status"] == "MODIFIED" for x in assembly_records),
        "present_displaced_candidates": sum(x["status"] == "PRESENT_DISPLACED_CANDIDATE" for x in assembly_records),
        "uncertain": sum(x["status"] == "UNCERTAIN" for x in assembly_records),
    }
    return {
        "test_image_name": test_path.name,
        "test_image_path": str(test_path),
        "summary": summary,
        "assemblies": assembly_records,
        "overlay_path": str(overlay_path),
        "contact_sheet_path": str(contact_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="One-file golden-reference fastener inspection")
    parser.add_argument("--reference", type=Path, default=REFERENCE_PATH,
                        help="Known-good physical reference image (default BG_00.png)")
    parser.add_argument("--test-dir", type=Path, default=SAMPLE_DIR,
                        help="Folder containing BG_00_TestImage*.png")
    parser.add_argument("--test-image", type=Path, action="append", default=[],
                        help="Explicit test image; may be supplied more than once")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    reference = read_bgr(args.reference)
    if args.test_image:
        seen: set[Path] = set()
        test_images = []
        for path in args.test_image:
            resolved = path.resolve()
            if resolved.is_file() and resolved not in seen:
                test_images.append(resolved)
                seen.add(resolved)
    else:
        expected = [args.test_dir / name for name in DEFAULT_TEST_IMAGES]
        missing = [path.name for path in expected if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "The following expected test images are missing from "
                f"{args.test_dir}: {', '.join(missing)}"
            )
        test_images = [path.resolve() for path in expected]

    if not test_images:
        raise FileNotFoundError("No valid test images were supplied.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for folder in (args.output_dir / "overlays", args.output_dir / "contact_sheets"):
        if folder.exists():
            for old_file in folder.glob("*.png"):
                old_file.unlink()
    results = {
        "project_id": "sample_001",
        "reference_image": str(args.reference),
        "test_dir": str(args.test_dir),
        "reference_assumption": "BG_00.png is a known-good assembly captured with the same camera framing.",
        "fixed_fastener_centers_xy": {x["name"]: list(x["center_xy"]) for x in ASSEMBLIES},
        "method": {
            "comparison": "local physical-image comparison against golden reference",
            "washer_region": f"annulus radius {WASHER_INNER_RADIUS}-{WASHER_OUTER_RADIUS} px",
            "hex_head_region": f"disk radius 0-{HEX_RADIUS} px",
            "notes": [
                "No CAD homography is needed when test and reference photographs share the same framing.",
                "ABSENT requires both washer and hex-head regions to become low-texture/low-edge compared with reference.",
                "MODIFIED means local appearance changed but absence criteria were not met.",
                "PRESENT_DISPLACED_CANDIDATE requires a strong shifted local template match.",
                "This is a same-view reference comparator, not a general detector for arbitrary camera viewpoints.",
            ],
        },
        "test_images": [],
    }

    for test_path in test_images:
        item = process_one(reference, test_path, args.output_dir)
        results["test_images"].append(item)

    assembly_names = [x["name"] for x in ASSEMBLIES]
    header = ["TEST IMAGE", "TOP-LEFT", "TOP-RIGHT", "BOTTOM-RIGHT", "BOTTOM-LEFT", "CENTRE", "TOTAL"]
    rows = []
    for item in results["test_images"]:
        by_name = {x["assembly"]: x["status"] for x in item["assemblies"]}
        counts = item["summary"]
        total = f"P{counts['present']} A{counts['absent']} M{counts['modified']} U{counts['uncertain']}"
        rows.append([
            item["test_image_name"],
            *[display_status(by_name[name]) for name in assembly_names],
            total,
        ])
    widths = [max(len(header[i]), *(len(row[i]) for row in rows)) for i in range(len(header))]
    print("\nASSEMBLY INSPECTION — ALL TEST IMAGES")
    print(" | ".join(header[i].ljust(widths[i]) for i in range(len(header))))
    print("-+-".join("-" * width for width in widths))
    for row in rows:
        print(" | ".join(row[i].ljust(widths[i]) for i in range(len(row))))

    json_path = args.output_dir / "inspection_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    html_path = args.output_dir / "inspection_report.html"
    write_report(html_path, results)

    print(f"\nCompleted: {len(results['test_images'])} test images, "
          f"{len(ASSEMBLIES)} assemblies per image.")
    print(f"HTML report : {html_path}")
    print(f"JSON report : {json_path}")
    print(f"Image output: {args.output_dir / 'overlays'}")
    print(f"Crop sheets : {args.output_dir / 'contact_sheets'}")
    return 0


if __name__ == "__main__":
    main()
