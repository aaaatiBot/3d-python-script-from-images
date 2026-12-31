# `img2bpy` — Exact 4-Step Workflow

> **Rule 0:** Shape comes FIRST. Do **not** generate a 3D model until the clean 2D line drawing matches the reference PNG. Do **not** tune colors until the 3D shape matches across rotated views.

## Step 1 — Clean Line Drawing (NO 3D yet)
- Take the input PNG on a clean white background.
- Trace the **outer border** with a crisp, solid, continuous black line.
- Trace the **inner curves** (rim, neck, shoulder, flower centers, overlapping flower boundaries, stems) with simple, definite, continuous lines — **no dot-dot noise**.
- Overlay on the reference PNG to confirm the line drawing matches before moving to Step 2.

## Step 2 — 360° ÷ 5° = 72 Degree-by-Degree Line Drawings → 3D Shape
- Start from the approved front (`0°`) line drawing.
- Rotate `5°` at a time across `360°` (`0°, 5°, 10°, …, 355°`) to deduce:
  - Cross-sections of symmetric parts (vase `r(z)` revolution).
  - Exact center position, size, tilt angle, and plane of each non-symmetric part (each of the 6 flowers, each stem path).
- Conclude the true 3D model from all 72 deduced silhouettes — never guess coordinates.

## Step 3 — Material, Texture & Reflection Detection
- Detect what each region actually is (e.g., matte ceramic vase, velvet flower petals, waxy green stem/calyx) and how reflective/rough it is.
- Let **real 3D lighting and rendering** create depth and shadows — do not fake depth by painting random dark patches.

## Step 4 — Color → Screenshot → Compare Loop
- Fill each region with the exact color sampled from the reference PNG (using a smooth natural gradient only where real petals/ceramic transition or where lighting alone cannot reproduce the shadow).
- Render a locked front screenshot, compare pixel-by-pixel against the reference PNG, adjust color/gradient/lighting, and repeat until both **shape** and **color** match.
