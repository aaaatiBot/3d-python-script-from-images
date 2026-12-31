# 3D Python Script from Images (`img2bpy`)

A reusable agent skill and toolkit for converting **reference images** (props, tools, crops, objects, characters, turnarounds, and grids) into **clean, editable, volumetric Blender Python scripts (`.py`)** and **`.blend` files** with automated **render-and-repair validation**.

> **Design rule:** Real 3D volume only. Never paste 2D cutouts onto flat planes pretending to be 3D, and never stack raw primitives as a substitute for structured geometry.

---

## Supported Modes

| Mode | Best for | Approach |
| :--- | :--- | :--- |
| **A. Parametric Procedural** (`generators/parametric_props.py`) | Cylindrical, lofted, beveled, modular props (bamboo, tools, containers, crops, furniture) | Measure proportions & palette → generate clean `bpy`/`bmesh` Python with named constants |
| **B. Silhouette / Visual Hull** (`generators/silhouette_visual_hull.py`) | Organic props with front/side references, plush/stylized shapes | Extract alpha silhouettes → inflate/carve volumetric mesh → smooth + UV unwrap |
| **C. Hybrid Reference-Projected 3D** (`generators/hybrid_reference_projection.py`) | Characters, creatures, and richly painted artwork | Sculpt clean 3D base volume → project reference artwork as albedo → add separate movable parts + rig + optional outline |

---

## Closed-Loop Pipeline

```text
Reference Image
   │
   ▼
1. analyze_reference.py      ──► asset_spec.json + mask.png
   │
   ▼
2. Generate build_<asset>.py (Mode A / B / C with named constants)
   │
   ▼
3. run_blender_build.py      ──► <asset>.blend + renders (front, 3/4, side, back, clay)
   │
   ▼
4. validate_silhouette.py    ──► validation_report.json (IoU, bbox ratio, depth ratio ≥ 0.30)
   │
   ▼
5. stitch_compare_sheet.py   ──► comparison_sheet.png
   │
   ▼
6. Repair failing constants & re-run (max 3–5 iterations)
```

---

## Repository Structure

```text
3d-python-script-from-images/
├── README.md
├── LICENSE
├── .gitignore
├── SKILL.md
├── .agents/skills/reference-image-to-blender-python/
│   ├── SKILL.md
│   ├── references/
│   │   ├── bpy-patterns.md
│   │   ├── mode-selection.md
│   │   └── validation-metrics.md
│   └── scripts/
│       ├── analyze_reference.py
│       ├── run_blender_build.py
│       ├── validate_silhouette.py
│       └── stitch_compare_sheet.py
├── generators/
│   ├── __init__.py
│   ├── parametric_props.py
│   ├── silhouette_visual_hull.py
│   ├── hybrid_reference_projection.py
│   └── facial_parts_and_rig.py
├── examples/
│   └── starter_scene/
└── tests/
    └── test_pipeline_smoke.py
```

---

## Environment

- **Blender:** 5.3.1 (default engine `BLENDER_EEVEE`, Standard view transform)
- **Python:** 3.11+ with `Pillow` and `numpy` (zero mandatory OpenCV dependency)
- **OS:** Windows (paths configurable via `--blender` flag or `BLENDER_PATH` env var)

---

## Quick Start

### 1. Create a starter `.blend` scene & renders
```powershell
python .agents/skills/reference-image-to-blender-python/scripts/run_blender_build.py `
  --script generators/parametric_props.py `
  --output-dir examples/starter_scene `
  --asset-name starter_prop
```

### 2. Analyze a reference image
```powershell
python .agents/skills/reference-image-to-blender-python/scripts/analyze_reference.py `
  --image path/to/reference.png `
  --output-dir examples/my_asset `
  --asset-name my_asset
```

### 3. Validate render vs reference silhouette
```powershell
python .agents/skills/reference-image-to-blender-python/scripts/validate_silhouette.py `
  --reference examples/my_asset/my_asset_mask.png `
  --render examples/my_asset/renders/front.png `
  --blend-metrics examples/my_asset/mesh_metrics.json `
  --output examples/my_asset/validation_report.json
```

### 4. Stitch a comparison sheet
```powershell
python .agents/skills/reference-image-to-blender-python/scripts/stitch_compare_sheet.py `
  --reference path/to/reference.png `
  --renders-dir examples/my_asset/renders `
  --output examples/my_asset/comparison_sheet.png
```

---

## Running Smoke Tests

```powershell
python tests/test_pipeline_smoke.py
```

---

## License

MIT — see [LICENSE](LICENSE).
