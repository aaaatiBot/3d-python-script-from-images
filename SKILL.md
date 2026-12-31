---
name: reference-image-to-blender-python
description: Convert any reference image (props, crops, tools, objects, characters, turnarounds, grids) into clean, editable, volumetric Blender Python scripts (.py) and .blend files with automated render-and-repair validation.
---

# Reference Image to Blender Python (`img2bpy`)

Use this skill whenever the user wants to turn one or more 2D reference images into a reusable, editable, volumetric **Blender Python script (`build_<asset>.py`)** and verified **`.blend` file**.

Full instructions, mode selection rules, `bpy` patterns, validation metrics, and scripts live in:
- [.agents/skills/reference-image-to-blender-python/SKILL.md](.agents/skills/reference-image-to-blender-python/SKILL.md)
- [.agents/skills/reference-image-to-blender-python/references/mode-selection.md](.agents/skills/reference-image-to-blender-python/references/mode-selection.md)
- [.agents/skills/reference-image-to-blender-python/references/bpy-patterns.md](.agents/skills/reference-image-to-blender-python/references/bpy-patterns.md)
- [.agents/skills/reference-image-to-blender-python/references/validation-metrics.md](.agents/skills/reference-image-to-blender-python/references/validation-metrics.md)

## Quick Workflow

1. **Analyze** the reference image with `analyze_reference.py` → `asset_spec.json` + `<asset>_mask.png`.
2. **Choose mode** (A: Parametric Procedural, B: Silhouette/Visual Hull, C: Hybrid Reference-Projected 3D).
3. **Generate** `build_<asset>.py` with named measurement constants and clean `bpy`/`bmesh` geometry.
4. **Build & Render** headless via `run_blender_build.py` → `<asset>.blend` + `front`, `three_quarter`, `side`, `back`, `clay` renders + `mesh_metrics.json`.
5. **Validate** with `validate_silhouette.py` → `validation_report.json` (depth ratio ≥ 0.30, IoU, bbox match, flat-plane check).
6. **Compare** via `stitch_compare_sheet.py` → `comparison_sheet.png`.
7. **Repair** only failing named constants/functions and repeat (max 3–5 iterations).
