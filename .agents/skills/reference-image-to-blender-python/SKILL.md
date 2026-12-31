---
name: reference-image-to-blender-python
description: Universal img2bpy skill — convert ANY arbitrary PNG image (props, characters, vehicles, furniture, plants, animals, machines, multi-object scenes, turnarounds, grids) into clean, editable, volumetric Blender Python (.py) + .blend files with recursive scene-graph decomposition and progressive render-compare-repair validation targeting >= 90% visual match.
---

# `img2bpy` — Universal Reference Image to Blender Python

## Core Mission & Hard Rules

1. **100% general architecture.** Never hardcode object-specific names (e.g., "vase", "flower", "character") inside core analyzers, dispatchers, or validators. Every input PNG is dynamically isolated, triaged, decomposed into a recursive `scene_graph.json`, and dispatched to modular `generators/`.
2. **NO flat-plane cutouts.** Never paste 2D PNGs onto flat planes/billboards pretending to be 3D geometry (only explicitly requested UI/banner planes are exempt).
3. **NO primitive stacking.** Never assemble raw spheres/capsules into snowmen/mannequins as finished geometry.
4. **Named constants everywhere.** Every dimension, curve point, bevel, segment count, instance transform, and color hex lives as a named constant at the top of `build_<asset>.py`.
5. **Bottom-up Lego assembly + repair loop.** Build atomic parts → assemblies → full scene. Compare at every stage against the matching crop of the input PNG, targeting **≥ 0.90** overall similarity (`IoU`, `SSIM`, `Lab ΔE`, luminance/shadow, and 3D depth sanity).

---

## 5-Stage Universal Pipeline

### Stage 1: Ingest & Foreground Isolation (`analyze_scene.py`)
- Accepts ANY PNG: transparent alpha, pure white, solid/gradient background, or complex scene.
- Auto-detects background, extracts clean foreground mask, detects layout (`single_object`, `multi_object`, `turnaround_or_grid`).
- Computes tight bbox, aspect ratio, dominant Lab/sRGB palette, estimated lighting direction (from luminance gradient), principal axis, horizontal symmetry, and rotational/radial hints.
- Emits `scene_analysis.json`, `<asset>_mask.png`, and initial draft `scene_graph.json` with cropped region images when applicable.

### Stage 2: Universal Semantic + Geometric Triage (`scene_graph.json`)
Classify each region/part dynamically using contour/symmetry metrics + multimodal reasoning (see [references/triage-taxonomy.md](references/triage-taxonomy.md)):
- `rotational_lathe` → `lathe_revolve.py`
- `organic_loft` → `loft_sections.py`
- `tubular_sweep` → `sweep_curve.py`
- `radial_array` → `radial_array.py`
- `extruded_profile` → `extrude_profile.py`
- `hard_surface` → `hard_surface_blocks.py`
- `organic_remesh` → `organic_remesh.py`
- `articulated_character` → `facial_or_articulated.py`
- `hybrid_projection` → `hybrid_projection_mode.py`

**Recursive decomposition:**
- `Root → Assemblies → Sub-assemblies → Atomic Parts`
- Whenever similar sub-shapes appear `N ≥ 2` times, extract **ONE archetype** and record `N` instance transforms (`centroid_2d`, `scale`, `rotation`, `tilt`, `z_order`, `color_override`).

### Stage 3: Strategy Dispatch & Code Generation (`generators/`)
- Generate clean, standalone `build_<asset>.py` invoking modular generators from `generators/` with explicit named constants.
- Infer procedural materials and lighting via `pattern_and_material.py` (matte/glossy/metallic/foliage response, solid/gradient/stripe/plaid procedural nodes).

### Stage 4: Headless Build & Multi-View Proof (`run_blender_build.py`)
- Executes `build_<asset>.py` in **Blender 5.3.1** (`BLENDER_EEVEE`, `Standard` view transform).
- Saves `<asset>.blend`, writes `mesh_metrics.json` (world bbox, vertex/face counts, `depth_ratio`, `plan_roundness`, `is_flat_plane`).
- Renders `front`, `three_quarter`, `side`, `back`, and `clay` proof images.

### Stage 5: Progressive Compare & Repair (`compare_renders.py` + `stitch_progress_sheet.py`)
- Measures:
  - **Silhouette IoU** (normalized alpha overlap)
  - **SSIM** (structural similarity on aligned foreground crops)
  - **Lab ΔE** (perceptual color match converted to `[0, 1]` score)
  - **Luminance / shadow similarity**
  - **3D depth & volume sanity** (hard fail if flat plane `depth_ratio < 0.15`)
- Writes `validation_report.json` with exact failing metrics + actionable repair hints + `diff_heatmap.png`.
- Stitches reference, stage renders, and diff heatmaps into `progress_sheet.png`.
- **Repair loop:** adjust ONLY failing named constants/generator choice, re-render, repeat (max 4–6 iterations per part/scene).
