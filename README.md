# CAD Inspection — Reference-Based Fastener Inspection

A classical computer-vision prototype for checking five visible fastener assemblies on a mechanical enclosure. The current inspection compares test photographs against a known-good physical reference image.

## What this project does

The final inspection program checks five predefined front-panel fastener locations in a test image. At each location it compares the washer region and hex-head region with the corresponding regions in `BG_00.png`, a known-good physical assembly photograph.

It reports each assembly as `PRESENT`, `ABSENT`, `MODIFIED`, `UNCERTAIN`, or a possible displacement candidate (`DISPLACED?`). It produces annotated images, reference-versus-test comparison sheets, JSON results, and an HTML report.

The current program is a **same-view golden-reference comparator**. It expects the test photographs to retain the reference camera viewpoint, framing and resolution. It does not currently inspect all 32 CAD components or perform arbitrary CAD-to-photo matching.

## Example results

The saved results for the three supplied test photographs are:

| Test photograph | Top-left | Top-right | Bottom-right | Bottom-left | Centre |
|---|---|---|---|---|---|
| `BG_00_TestImage.png` | PRESENT | **ABSENT** | PRESENT | PRESENT | PRESENT |
| `BG_00_TestImage2.png` | PRESENT | **MODIFIED** | PRESENT | PRESENT | PRESENT |
| `BG_00_TestImage3.png` | **MODIFIED** | PRESENT | PRESENT | PRESENT | PRESENT |

These are results for the supplied example images, not a general accuracy benchmark.

### Annotated outputs

| Test image 1 | Test image 2 | Test image 3 |
|---|---|---|
| ![Test image 1 inspection](assets/bg_00_testimage_inspection.png) | ![Test image 2 inspection](assets/bg_00_testimage2_inspection.png) | ![Test image 3 inspection](assets/bg_00_testimage3_inspection.png) |

## Processing overview

```mermaid
flowchart TD
    A[Known-good physical reference<br/>BG_00.png] --> C[Fixed fastener coordinates]
    B[Test photograph] --> D[Extract corresponding local patches]
    C --> D
    D --> E[Washer annulus and hex-head regions]
    E --> F[Compute image evidence<br/>MAD, SSIM, texture, edge density]
    F --> G[Rule-based component decisions]
    G --> H[Combine washer and hex-head results]
    H --> I[Assembly status]
    I --> J[Annotated image and comparison sheet]
    I --> K[JSON and HTML reports]
```

For the algorithm, metrics, decision rules and development history, see [`TECHNICAL.md`](TECHNICAL.md).

## Visual development assets

### Golden physical reference

`BG_00.png` is the known-good physical image used by the final comparator.

![Golden reference](assets/golden_reference.png)

### CAD preparation

The initial development included extracting component IDs from the CAD segmentation mask and analysing the resulting geometry. These images document that preparation work; the final inspection comparator does not load the CAD mask or homography at runtime.

| CAD segmentation | CAD geometry visualisation |
|---|---|
| ![CAD segmentation](assets/cad_segmentation.png) | ![CAD geometry](assets/cad_geometry_overlay.png) |

### Front-panel regions

The five regions below were prepared around the visible fastener assemblies. The final script uses fixed reference-image coordinates for these assemblies.

![Front-panel ROI contact sheet](assets/front_panel_rois.png)

## Quick start

### 1. Requirements

- Python 3.13 (the development environment used for this project)
- NumPy
- OpenCV-Python
- Ultralytics / PyTorch / CLIP (optional; only required for `src/detect_components.py`)

Install dependencies in Windows PowerShell from the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents virtual-environment activation, invoke the environment's Python executable directly in the next step.

### 2. Add the input images

Place the known-good image and three test images in:

```text
data/input/sample_001/
```

Expected files:

```text
BG_00.png
BG_00_TestImage.png
BG_00_TestImage2.png
BG_00_TestImage3.png
```

`BG_00.png` must depict the correctly assembled reference object. Test images should be captured with the same viewpoint, framing, resolution and sufficiently similar lighting.

### 3. Run inspection

From the repository root:

```powershell
.\.venv\Scripts\python.exe .\src\inspect_assembly.py
```

The default run processes the three named test images once each.

To process selected images explicitly:

```powershell
.\.venv\Scripts\python.exe .\src\inspect_assembly.py `
  --test-image .\data\input\sample_001\BG_00_TestImage.png `
  --test-image .\data\input\sample_001\BG_00_TestImage2.png
```

To change the output folder:

```powershell
.\.venv\Scripts\python.exe .\src\inspect_assembly.py `
  --output-dir .\data\output\custom_run
```

## Generated files

The default output location is:

```text
data/output/sample_001/final_inspection/
├── inspection_results.json
├── inspection_report.html
├── overlays/
│   ├── BG_00_TestImage_overlay.png
│   ├── BG_00_TestImage2_overlay.png
│   └── BG_00_TestImage3_overlay.png
└── contact_sheets/
    ├── BG_00_TestImage_contact_sheet.png
    ├── BG_00_TestImage2_contact_sheet.png
    └── BG_00_TestImage3_contact_sheet.png
```

- **JSON:** assembly decisions, underlying metrics, template-match information and output paths.
- **HTML:** cross-image summary and detailed per-image evidence.
- **Overlays:** full test photographs marked with the assembly decisions.
- **Contact sheets:** paired crops showing the golden reference and test region.

## Repository structure

```text
vizExpert/
├── README.md
├── TECHNICAL.md
├── .gitignore
├── requirements.txt
├── assets/
├── src/
│   ├── assess_capture_quality.py
│   ├── detect_components.py
│   ├── extract_cad_geometry.py
│   ├── extract_cad_masks.py
│   ├── extract_physical_rois.py
│   ├── inspect_assembly.py
│   ├── load_inputs.py
│   ├── localize_assembly.py
│   ├── project_component_masks.py
│   ├── register_front_panel.py
│   ├── validate_inputs.py
│   └── visualize_cad_geometry.py
└── data/
    └── input/
        └── sample_001/
            ├── 0000.json
            ├── BG_00.png
            ├── BG_00_TestImage.png
            ├── BG_00_TestImage2.png
            ├── BG_00_TestImage3.png
            ├── FG_00.png
            └── Mask_00_00.bmp
```

Raw images may be large. Keep them out of Git when repository size or privacy is a concern; provide a separate dataset location or instructions for obtaining them.

## Important limitations

- Five predefined front-panel assemblies are inspected; the program does not classify all 32 CAD components.
- Assembly coordinates are fixed in the golden-reference image. Different camera poses, scale, rotation or framing require registration or coordinate re-estimation.
- Equal image dimensions do not guarantee equal camera pose or alignment.
- Lighting, exposure, shadows, focus and metallic reflections can change image metrics.
- `MODIFIED` means that the local appearance differs from the reference; it does not establish the physical cause or prove a mechanical defect.
- `DISPLACED?` is a candidate from local template matching and needs visual confirmation.
- The three supplied test images are demonstration examples. They are insufficient to establish general precision, recall or production reliability.
- The final comparator does not perform 3D pose estimation, dimensional metrology or millimetre-level tolerance verification.
