---
name: reference-image-to-blender-python
description: Convert reference images (single image, turnaround sheet, or props grid on plain/white background) into clean, editable, volumetric Blender Python scripts (.py) and .blend files with closed-loop silhouette and depth validation.
---

# Reference Image to Blender Python (`img2bpy`)

## Design Principles

1. **NO flat-plane cutouts.** Never paste 2D images onto flat planes/billboards pretending to be 3D (explicit UI/banner planes are the only exception when asked).
2. **NO primitive stacking.** Never stack raw spheres/capsules ("snowman/Play-Doh") as finished character geometry.
3. **Named constants everywhere.** Every dimension, bevel, segment count, angle, and color hex lives at the top of `build_<asset>.py` as a named constant so repairs are surgical and readable.
4. **Closed-loop validation.** Always build → render → measure → repair (max 3–5 iterations). Never declare an asset done from code inspection alone.
5. **Blender 5.3.1 compatibility.** Target `BLENDER_EEVEE` with `Standard` view transform and clean `bmesh` + node-based `Principled BSDF` materials.

---

## Input Contract

Accepted inputs:
- **Single reference image** (`.png`/`.jpg`/`.webp`, ideally on white/solid/transparent background).
- **Turnaround sheet** (front + side + back + 3/4 views).
- **Props grid** (multiple isolated assets on white background — split into individual crops before running `analyze_reference.py`).

---

## Output Contract

Every asset build directory produces:
- `asset_spec.json` — extracted bbox, aspect ratio, fill ratio, dominant RGB/hex palette, symmetry estimate.
- `<asset>_mask.png` — binary foreground alpha mask extracted from the reference.
- `build_<asset>.py` — standalone, editable Blender Python script with named constants.
- `<asset>.blend` — saved Blender 5.3.1 file containing the built asset, studio camera rig, and lights.
- `mesh_metrics.json` — measured 3D bounding box `(x, y, z)`, vertex/face counts, `depth_ratio`, flat-plane flag.
- `renders/` — `front.png`, `three_quarter.png`, `side.png`, `back.png`, `clay.png`.
- `validation_report.json` — IoU, bbox delta, depth ratio check, pass/fail summary, repair hints.
- `comparison_sheet.png` — side-by-side visual sheet: reference + renders.

---

## Reference Dissection Steps

1. **Background removal:** Detect border background color (white/neutral or existing alpha) and extract clean foreground mask.
2. **Contour & bounding box:** Measure tight `(x0, y0, x1, y1)`, width/height ratio, and fill ratio.
3. **Palette sampling:** Quantize foreground pixels into top 5–8 dominant colors (hex + sRGB).
4. **Symmetry check:** Compare left half vs mirrored right half of the alpha mask.
5. **Part decomposition:** Identify primary body/stem, secondary attachments (handles, lids, straps, limbs, leaves), and surface accents.
6. **Anchor proportions:** Express secondary dimensions as ratios of overall height (`HEIGHT = 1.0`).

---

## Mode Selection (see `references/mode-selection.md`)

- **Mode A (`parametric_props`):** Best for geometric/modular/cylindrical props (bamboo, pots, tools, furniture, crops, crates).
- **Mode B (`silhouette_visual_hull`):** Best for organic silhouettes with front + side references (plush, sculpted figurines, stylized fish/gourds).
- **Mode C (`hybrid_reference_projection`):** Best for characters and richly painted artwork (clean sculpted 3D base volume + UV-projected reference albedo + separate movable facial parts + armature + outer cartoon outline).

---

## Validation Thresholds (see `references/validation-metrics.md`)

| Metric | Target | Hard Fail |
| :--- | :--- | :--- |
| Depth Ratio (`min(width, depth) / max(width, height, depth)`) | ≥ 0.30 | < 0.15 (flat plane!) |
| Silhouette IoU (front view) | ≥ 0.75 | < 0.55 |
| Aspect Ratio Error | ≤ 15% | > 30% |
| Watertight / Manifold | Prefer manifold | Broken/inverted normals |
| Non-empty render | All 5 views rendered | Any blank/missing view |

---

## Repair Loop Rules

1. Read `validation_report.json` and visually inspect `comparison_sheet.png`.
2. Identify the **top 1–2 failing metrics** (e.g., too thin in Y, aspect ratio too wide, part offset).
3. Edit **only** the corresponding named constants or helper function in `build_<asset>.py`.
4. Re-run `run_blender_build.py` → `validate_silhouette.py` → `stitch_compare_sheet.py`.
5. Stop when all checks pass or after **5 iterations** (report remaining delta clearly).
