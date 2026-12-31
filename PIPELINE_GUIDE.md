# Complete PNG → 3D / 2D-in-3D Cartoon Pipeline Guide

This documents the **exact 5-step process** proven in this repository (`aaaatiBot/3d-python-script-from-images`) to turn any PNG into a clean, editable, multi-angle Blender asset — in **photorealistic stolen-UV 3D** OR **2D-in-3D cel-shaded cartoon**.

---

## Step 1 — Clean Pen-Plotter Line Drawing (No 3D Yet)
- Isolate the subject from the white/transparent background.
- Extract the **exact smooth outer boundary** (Gaussian-smoothed rows/curves — zero stair-steps, zero edge-filter noise).
- Detect **dark-area hints** (centers, petal crevices, shadows, stems) and map where every unique part sits.
- Plot clean, smooth, pure-Python vector pen strokes (**PNG + scalable SVG**) with proper back-to-front overlap and realistic shapes (e.g., two-whorl rounded S-curved petals, fuzzy floret rings, solid-black vs open centers).
- **Review gate:** Visually check the `50/50 Locked Overlay` until every part sits in the right place before touching 3D.
- **Script:** `.agents/skills/grid-crop-to-blender-python/scripts/python_plotter_flowers.py` (and `plot_coloring_book_final.py`, `connect_hints_to_lines.py`).

## Step 2 — 72 Degree-by-Degree Sketches (360° ÷ 5°)
- Assign each part from Step 1 a consistent 3D position `(x, y, z)`, tilt, and facing angle.
- Rotate `5°` at a time across the full `360°` circle (`000°, 005°, …, 355°` = **72 sketches**).
- Apply real horizontal foreshortening, Z-depth painter's sorting, and rear-side geometry (e.g., green calyx backs on flowers).
- Output all 72 frames, a `9×8` contact sheet, a `key_8_angles_sheet.png`, and a `360°` turnaround GIF.
- **Script:** `.agents/skills/grid-crop-to-blender-python/scripts/generate_72_sketches.py`.

## Step 3 — Pure 3D Wireframe / Line Structure in Blender
- Build **ONLY 3D edge/curve lines** in Blender 5.3.1 (zero solid fills, zero colors):
  - Symmetric containers → latitude rings + meridian ribs + flared rim + hollow inner mouth ring.
  - Layered/radial parts → center ovals, floret rings, curved overlapping petal outlines, calyx back cages.
  - Connecting parts → curved 3D stem splines entering the hollow opening.
- Save `wireframe_config.json` (locked geometry source of truth!) and `<asset>_wireframe.blend`.
- Render `000°`, `045°`, `090°`, `180°` proof and inspect live in Blender.
- **Script:** `.agents/skills/grid-crop-to-blender-python/scripts/build_step3_wireframe.py`.

## Step 4 — Skin & Texture (Two Interchangeable Finishes — Geometry Locked!)
Load `wireframe_config.json` verbatim so the approved wireframe **never shifts**:

### Option A: Photorealistic "Stolen PNG" Camera-UV Projection
- Project exact orthographic `(u, v)` coordinates onto every mesh from `ref.png`.
- Use a view-consistent shader (`Normal.Y` blend):
  - **Front-facing normals** → exact real photographic PNG texture (`IoU=0.920`, `mean ΔE=2.27`, `90.84%` `ΔE ≤ 3.0`).
  - **Side/back normals** → clean matching solid ceramic / petal-back / green calyx `Principled BSDF` (zero rear stretching).
- **Script:** `.agents/skills/grid-crop-to-blender-python/scripts/build_step4_stolen_uv.py`.

### Option B: 2D-in-3D Cel-Shaded Cartoon (Looks 2D From Every Angle)
- Apply crisp 2-tone `CONSTANT` `ColorRamp` cel/toon shading (`Shader → RGB`).
- Add **importance-scaled black ink borders**:
  - **Thickest** (`0.013`) inverted-hull `Solidify` border on the **hero outer silhouette** (vase).
  - **Medium** (`0.0032–0.0038`) inverted-hull borders on **secondary parts** (flowers, calyx backs, stems).
  - **Thinnest** (`0.0009–0.0020`) **Step 3 wireframe ink curves** on **internal details** (rim lip, inner mouth oval, center ovals, halo rings).
- Because the borders are real 3D geometry, the asset reads like a crisp hand-inked 2D cartoon from **every 360° angle**.
- **Script:** `.agents/skills/grid-crop-to-blender-python/scripts/build_step5_cartoon.py`.

## Step 5 — Multi-View Proof & Delivery
- Render `000°`, `045°`, `090°`, `180°` proof sheet on pure white `#FFFFFF` (`Standard` view transform, `Look: None`, `Exposure: 0`).
- Open the `.blend` file live on desktop in Blender (`Z → Material Preview` / `Rendered`, `Numpad 0` for front camera).
- Commit and push all scripts, configs, `.blend` files, and proof sheets to GitHub.

---

## Step 6 — Object-Aware Cartoon Texture Overlay & Translucency Rendering

Before texturing or rendering **any** PNG, answer **two questions**:

1. **What objects are in the scene, and how many?**
   - Example (cucumber vine): `cucumbers (2 mature + 1 baby)`, `leaves (5)`, `yellow blossoms (2)`, `main stem (1)`, `tendril (1)`.
2. **What is each object's real surface texture & light behavior?**
   - **Geometry-based stylized cartoon texture + black ink overlays (never flat noise):**
     * **Solid / bumpy fruits** (e.g., cucumbers): small raised cartoon bumps/warts scattered organically along the body + subtle thin black ink ridge/bump curves.
     * **Veined leaves:** overlay a crisp **black-ink radiating vein mesh** (central midrib + branching lateral veins) hugging the cupped 3D leaf surface.
     * **Flowers / blossoms:** multi-petal layered blossoms with a smooth **warm-to-bright color gradient** + thin black ink petal borders.
   - **Transparency & shadow response determines how each object renders:**
     * **Opaque solids** (cucumbers, ceramic vases, wood, stone): `0%` translucency, **crisp harsh cel shadow** on the unlit side.
     * **Thin / translucent objects** (leaves, flower petals, cloth): **soft subsurface/translucency** (`Subsurface Weight 0.45–0.65`, warm backlit tint) and **softer shadows** so light passes naturally through them.
