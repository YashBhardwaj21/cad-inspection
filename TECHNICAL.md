# Technical Explanation — CAD Inspection Project

This document explains the technical decisions, image-processing pipeline, measurement features, status logic and limitations of the current implementation in `src/inspect_assembly.py`.

## 1. Problem formulation

The original objective was to compare a CAD-defined mechanical assembly with a physical assembly photograph and identify whether components were present, missing, displaced or modified.

The early work investigated a CAD-guided route:

1. Extract component identities from the CAD segmentation mask.
2. Analyse the geometry of each segmented component.
3. Register CAD coordinates to the physical photograph.
4. Project the component masks into physical-image coordinates.
5. Extract local physical regions and inspect the expected components.

The final runnable inspection program takes a narrower route. It treats `BG_00.png` as a known-good physical reference and compares five predefined front-panel fastener assemblies in each test photograph. It does not use CAD segmentation, projected masks or the homography during its final inspection run.

This distinction is important: the current executable solves a fixed-view, reference-based appearance-inspection problem. It is not a general CAD-to-real object detector.

## 2. Why a golden-reference method was selected

A generic object detector must infer what a bolt, washer or nut looks like and locate it in the image. The supplied fasteners are relatively small, metallic, visually similar and partly occluded by their stacked arrangement.

YOLO-World was evaluated with prompts including `bolt`, `hexagonal bolt`, `screw`, `washer`, `metal washer`, `nut` and `hex nut`. It did not return useful detections on the target assembly. A control inference on a general-purpose sample image returned detections, indicating that the model runtime was functioning; that control did not establish suitability for this mechanical image domain.

The approach was therefore reformulated. Because a known-good physical image and stable camera framing were available, the program could use known positions and compare local appearance directly. This avoids the need to discover every fastener from an unconstrained scene.

This decision does **not** imply that YOLO models cannot detect fasteners. A custom detector trained on representative, labelled images could be appropriate when the inspection must handle varying viewpoints, backgrounds, object scales or assembly configurations. That was not the route implemented here.

## 3. Current runtime inputs and assumptions

### Inputs

| Input | Role |
|---|---|
| `BG_00.png` | Known-good physical reference image |
| `BG_00_TestImage.png` | First test photograph |
| `BG_00_TestImage2.png` | Second test photograph |
| `BG_00_TestImage3.png` | Third test photograph |

### Acquisition assumptions

The comparator expects:

- the same image width and height as the reference;
- substantially unchanged camera viewpoint and object pose;
- stable scale and framing;
- sufficiently consistent exposure, illumination and focus;
- the assembly to remain in the same image coordinates.

The script checks image dimensions. It does not automatically register each test image to the reference. Equal dimensions alone do not prove geometric alignment.

## 4. Five inspected fastener assemblies

The program stores five fixed reference-image centres in `ASSEMBLIES`.

| Assembly | Centre `(x, y)` in pixels | Washer region identity | Hex-head identity |
|---|---:|---|---|
| Top-left | `(1534, 1084)` | `large_washer_4` | `hex_nut_BRep_1.017` |
| Top-right | `(2818, 1035)` | `large_washer_1` | `hex_nut_BRep_1.021` |
| Bottom-right | `(2693, 1982)` | `large_washer_3` | `hex_nut_BRep_1.019` |
| Bottom-left | `(1633, 2048)` | `large_washer_5` | `hex_nut_BRep_1.018` |
| Centre | `(2178, 1582)` | `large_washer_2` | `hex_nut_BRep_1.020` |

These are physical-image pixel coordinates derived from the supplied known-good image. They are not automatically found on each test image.

## 5. Local patch construction

For each assembly, the script extracts a square patch around its stored centre.

- `PATCH_RADIUS = 160`
- Patch size = `320 × 320` pixels

Within each patch, two masks are created using distance from the patch centre:

### Hex-head disk

The hex-head region is defined as:

\[
M_{hex}(x,y) = \mathbf{1}[r(x,y) \leq 78]
\]

where `r` is the distance from the patch centre in pixels.

### Washer annulus

The washer region is defined as:

\[
M_{washer}(x,y) = \mathbf{1}[86 \leq r(x,y) \leq 145]
\]

The washer annulus excludes the central hex-head region. These masks are circular approximations around the fastener centre; they are not learned segmentation masks and do not trace the exact physical boundary of each part.

## 6. Image preprocessing

The reference and test photographs are loaded with OpenCV and converted from BGR to grayscale. The region masks are applied to the corresponding grayscale patch.

Gaussian smoothing is used before Canny edge extraction to reduce small image variations. No deep neural feature extractor is used in the final inspection path.

## 7. Image evidence and metrics

The script evaluates the washer and hex-head regions independently. It calculates pixel difference, structural similarity, grayscale variation and edge density.

### 7.1 Mean Absolute Difference (MAD)

For `N` pixels in a region:

\[
MAD = \frac{1}{N}\sum_{i=1}^{N}|I_{ref}(i)-I_{test}(i)|
\]

A lower value indicates closer grayscale agreement. MAD is sensitive to brightness, exposure, shadows and small alignment errors.

### 7.2 Structural Similarity (SSIM)

The script implements a local SSIM map using Gaussian-window statistics. It calculates local means, variances and covariance, then averages the SSIM values over the selected region.

Conceptually, SSIM compares luminance, contrast and local structure. Higher values indicate greater structural similarity. In this implementation SSIM is a comparison feature, not a probability that a component is present.

### 7.3 Texture standard-deviation ratio

The script calculates grayscale standard deviation in the selected region for both images:

\[
R_{\sigma} = \frac{\sigma_{test}}{\max(\sigma_{ref},\epsilon)}
\]

A strong decrease can indicate that detailed fastener texture has been replaced by a relatively uniform background. It is only supporting evidence: reflections, blur or lighting changes can also change this statistic.

### 7.4 Canny edge-density ratio

Canny edge maps are computed for reference and test patches after Gaussian smoothing. Edge density is the fraction of pixels in the selected mask that are classified as edge pixels.

\[
R_{edge} = \frac{D_{test}}{\max(D_{ref}, 0.002)}
\]

A lower edge-density ratio may indicate that geometric detail has disappeared. This feature is not specific to missing parts; image blur, defocus and illumination changes can also reduce edge density.

### Metrics returned by the implementation

For each washer and hex-head region, the JSON records:

- `mean_absolute_difference`
- `ssim`
- `reference_std`
- `test_std`
- `std_ratio`
- `reference_edge_density`
- `test_edge_density`
- `edge_density_ratio`

These values make the rule-based decision traceable. They are not learned confidence scores.

## 8. Component-level decision thresholds

The current constants in `src/inspect_assembly.py` are:

| Constant | Value |
|---|---:|
| `UNCHANGED_MAD_MAX` | `2.0` |
| `UNCHANGED_SSIM_MIN` | `0.985` |
| `ABSENT_STD_RATIO_MAX` | `0.25` |
| `ABSENT_EDGE_RATIO_MAX` | `0.25` |
| `ABSENT_MAD_MIN` | `8.0` |
| `MODIFIED_MAD_MIN` | `4.0` |
| `MODIFIED_SSIM_MAX` | `0.95` |

The function `classify_component()` applies the rules in this order:

1. **PRESENT:** MAD is at most `2.0` and SSIM is at least `0.985`.
2. **ABSENT:** MAD is at least `8.0`, the test/reference texture standard-deviation ratio is at most `0.25`, and the edge-density ratio is at most `0.25`.
3. **MODIFIED:** MAD is at least `4.0` or SSIM is at most `0.95`.
4. **UNCERTAIN:** none of the above rules applies.

The order matters: the absence rule is evaluated before the modified rule. An individual washer or hex-head region can be classified as absent while the complete assembly is classified as modified.

The thresholds were selected against the supplied same-view examples. They are not calibrated production tolerances and have not been validated on a representative independent dataset.

## 9. Assembly-level status logic

The washer and hex-head status are combined in `combine_status()`.

| Washer | Hex head | Assembly decision |
|---|---|---|
| PRESENT | PRESENT | PRESENT |
| ABSENT | ABSENT | ABSENT |
| One region MODIFIED | Other region any non-absent state | MODIFIED |
| One region ABSENT | Other region PRESENT or MODIFIED | MODIFIED |
| Other combinations | — | UNCERTAIN |

A displacement candidate is checked first and can override the component-level combination.

The rationale recorded in JSON explains the selected assembly decision. `ABSENT` therefore requires both the washer region and the hex-head region to satisfy the absence rule. If only one part of the assembly appears absent, the whole assembly is classified as `MODIFIED` rather than `ABSENT`.

## 10. Local displacement candidate

The script also attempts to locate a shifted copy of the reference fastener texture.

1. Extract a `220 × 220` reference template (`MATCH_HALF_SIZE = 110`).
2. Extract a larger test search region with an additional `50`-pixel margin.
3. Convert the template and search region to Canny edge maps.
4. Run OpenCV `matchTemplate()` with `TM_CCOEFF_NORMED`.
5. Measure the best match location relative to the expected centre.

A candidate is returned when:

- match score is at least `0.65`; and
- estimated shift magnitude is at least `8` pixels.

The reported status is `PRESENT_DISPLACED_CANDIDATE`, displayed as `DISPLACED?`. This is deliberately a candidate, not a confirmed displacement measurement. Similar edge patterns elsewhere in the search area can produce a false match. The current search margin also limits the displacement range that can be detected.

## 11. Supplied example results

The saved results JSON for the three test images records:

| Test image | Top-left | Top-right | Bottom-right | Bottom-left | Centre | Counts |
|---|---|---|---|---|---|---|
| `BG_00_TestImage.png` | PRESENT | ABSENT | PRESENT | PRESENT | PRESENT | 4 present, 1 absent |
| `BG_00_TestImage2.png` | PRESENT | MODIFIED | PRESENT | PRESENT | PRESENT | 4 present, 1 modified |
| `BG_00_TestImage3.png` | MODIFIED | PRESENT | PRESENT | PRESENT | PRESENT | 4 present, 1 modified |

These results demonstrate the behaviour on the supplied examples. Three test images do not establish general accuracy, robust defect detection or a production false-acceptance rate.

## 12. Earlier CAD-processing work and its relationship to the final script

The project also contains an earlier CAD preparation workflow. It is useful project context but is not part of the final script's runtime dependency chain.

### CAD inputs

- `FG_00.png`: CAD reference image.
- `Mask_00_00.bmp`: component segmentation mask.
- `0000.json`: component-name and stencil-value mapping.
- `BG_00.png`: physical reference photograph.

The segmentation BMP is three-channel. The red channel (`mask[:, :, 2]`) carries the stencil values. It must not be converted to grayscale because doing so would destroy the component IDs.

### Mask extraction

The mask-extraction stage generated 32 component masks. Twenty-nine had non-zero source pixels; three expected stencil IDs (29, 30 and 31) had empty masks. Those empty masks indicate missing segmentation data, not proof that the corresponding physical components are absent.

### Geometry diagnostics

The CAD geometry stage analysed connected regions, component extents, pixel counts and fragmentation. Several masks were highly fragmented. Their global bounding boxes are therefore not necessarily meaningful physical component regions.

### Registration and mask projection

A planar homography and projected component masks were explored. A homography applies to a planar surface; it does not map front, top, rear and side surfaces as if they were one plane. The earlier registration outputs showed non-zero held-out landmark error and carried a warning about their planar scope.

### Why these stages are not used by the final comparator

The final `inspect_assembly.py` stores five physical reference-image coordinates and directly compares test-image patches with `BG_00.png`. It does not read `FG_00.png`, `Mask_00_00.bmp`, `0000.json`, CAD masks, the projected stencil map or `homography.json` when performing its final inspection.

This was a deliberate simplification for the current fixed-view test case. The CAD-preparation code remains useful if the project is extended to inspect additional components or needs a more general CAD-guided localization pipeline.

## 13. YOLO-World evaluation

YOLO-World was tested using open-vocabulary text prompts for common mechanical fasteners. The target image did not yield useful detections under the tested prompts and thresholds. Direct inference yielded only two extremely low-confidence boxes at irrelevant image-edge locations. A control image produced detections, showing that the model and inference stack were operational.

The result supports only this conclusion: the tested YOLO-World configuration was not useful for this particular assembly image. It does not show that every YOLO model is unsuitable for fastener detection.

A custom-trained object detector remains a possible alternative if the project later requires operation across camera poses or assembly variations. It would need a representative labelled dataset containing the intended component classes and relevant defect conditions.

## 14. Runtime implementation

The final program is `src/inspect_assembly.py`.

| Library | Use |
|---|---|
| Python standard library | Paths, JSON, argument parsing, HTML and numeric utilities |
| NumPy | Image-array and mask operations |
| OpenCV (`opencv-python`) | Image loading, grayscale conversion, Gaussian smoothing, Canny, template matching, drawing and image output |

YOLO-World, PyTorch and CLIP are not runtime dependencies of the final golden-reference comparator.

## 15. Outputs and traceability

The program generates:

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

The JSON is the machine-readable record. It includes per-assembly status, washer and hex-head statuses, numeric metrics, template-match score, estimated offset, rationale and output paths. The overlay gives a full-image summary; the contact sheet provides local visual comparison for each assembly.

## 16. Validation needed before operational use

A defensible inspection evaluation requires additional images beyond the three supplied cases.

Recommended validation data should include:

- multiple known-good assemblies captured repeatedly;
- each fastener removed individually;
- washer-only and hex-head-only removal cases;
- known displacements in more than one direction and magnitude;
- appearance changes that are not defects, such as expected lighting variation;
- variations in exposure, focus and camera placement that the system is expected to tolerate.

Thresholds should be calibrated using a calibration set and evaluated on a separate held-out set. Report per-class precision, recall, F1-score, confusion matrix, false acceptance rate and false rejection rate. Keep the evaluation split at the physical-object or capture-session level where possible so near-duplicate images do not leak between calibration and test sets.

For wider viewpoint tolerance, add image registration before local comparison or reconsider a detector trained on representative physical imagery. For metric dimension or 3D pose verification, this 2D same-view comparator is insufficient; calibrated camera geometry and suitable 3D or metrology inputs would be required.

## 17. Summary

The final implementation is a classical, rule-based golden-reference inspection prototype. It works by exploiting stable image geometry and a known-good physical example rather than attempting open-ended object recognition. It is a reasonable choice for the supplied fixed-view demonstration, provided its fixed-coordinate and controlled-imaging assumptions are respected. Its current outputs demonstrate the workflow; they do not establish production-grade accuracy or generalization.
