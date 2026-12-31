---
name: grid-crop-to-blender-python
description: Recursive divide-and-conquer PNG -> Blender Python skill. Splits ANY image into a recursive crop tree, fits exact parametric 3D curves (rounded Bezier blades, droop/cup, flattened ellipses, lathed profiles, sweeps) per leaf crop, renders and compares at every crop and merge stage until match >= 0.90.
---

# `grid-crop-to-blender-python`

## Why This Exists
One-shot primitive guesses produce spiky cones and sphere blobs that fail close-up inspection.
This skill enforces:
1. **Recursive Decomposition (`scripts/decompose_quadtree.py`):** Split any PNG into a tree of cropped sub-regions (`scene_tree.json`) until each leaf is readable and isolated.
2. **Exact Curve Fitting per Leaf Crop:** Use rounded/obovate Bézier profiles (`generators/bezier_petal_blade.py`), multi-tier overlap with droop/cup (`generators/radial_layers.py`), flattened perspective centers (`generators/ellipse_center.py`), smooth lathe profiles (`generators/lathe_revolve.py`), and spline sweeps (`generators/sweep_curve.py`).
3. **Crop-Level Compare-Repair Gate:** Render the atomic part alone from the matched camera angle and compare against its reference crop (`IoU`, `SSIM`, `Lab ΔE`, luminance) before merging upward.
4. **Bottom-Up Lego Merge-Compare Gate:** Merge sibling parts upward and re-verify at every stage until the full render matches the input PNG.
