#!/usr/bin/env python3
"""High-quality unique graphite pencil drawing renderer (`render_pencil_drawing.py`).

Uses NO duplicated templates and NO copying: every single flower petal, center disc,
stem, and ceramic vase curve is drawn uniquely from `ref.png` + `red_boundary_thin_lines.png`:
  1. Smooth continuous outer graphite contour + fine inner petal/center/stem pencil lines
  2. Real Color-Dodge / inverted-blur graphite sketch tone (captures exact petal ribs & fuzz!)
  3. Subtle directional diagonal graphite hatching inside darker areas (flower centers, burgundy/red
     petals, vase shadow side) so depth reads like a real artist's pencil sketch on paper
Pure NumPy + Pillow.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def dodge_blend(gray: np.ndarray, inv_blur: np.ndarray) -> np.ndarray:
    denom = np.maximum(1.0, 255.0 - inv_blur)
    return np.clip((gray * 255.0) / denom, 0.0, 255.0)


def run(ref_path: Path, trace_path: Path, out_dir: Path, upscale: int = 5, bg_tol: int = 20) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    im = Image.open(ref_path).convert("RGBA")
    arr = np.array(im)
    alpha = arr[:, :, 3]
    if np.mean(alpha < 245) > 0.05:
        fg = alpha > 128
        a_f = (alpha.astype(np.float32) / 255.0)[..., None]
        rgb = np.clip(arr[:, :, :3].astype(np.float32) * a_f + 255.0 * (1.0 - a_f), 0, 255).astype(np.uint8)
    else:
        rgb_i = arr[:, :, :3].astype(np.int16)
        border = np.concatenate([rgb_i[0], rgb_i[-1], rgb_i[:, 0], rgb_i[:, -1]], axis=0)
        bg = np.median(border, axis=0)
        fg = np.linalg.norm(rgb_i - bg, axis=2) > bg_tol
        rgb = np.where(fg[..., None], arr[:, :, :3], 255).astype(np.uint8)

    rh, rw = fg.shape
    W, H = rw * upscale, rh * upscale

    # Upscale reference cleanly for razor-sharp unique pencil detail
    rgb_hi = Image.fromarray(rgb, "RGB").resize((W, H), Image.Resampling.LANCZOS)
    gray_hi = rgb_hi.convert("L")
    fg_hi = np.array(
        Image.fromarray((fg.astype(np.uint8) * 255), "L")
        .resize((W, H), Image.Resampling.BICUBIC)
        .filter(ImageFilter.GaussianBlur(1.4))
    ) > 128

    # 1. Color-dodge graphite sketch (captures EVERY unique petal, rib, center dot, and stem!)
    g_arr = np.array(gray_hi, dtype=np.float32)
    inv_blur_fine = np.array(
        Image.fromarray((255.0 - g_arr).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(radius=6.0)),
        dtype=np.float32,
    )
    inv_blur_med = np.array(
        Image.fromarray((255.0 - g_arr).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(radius=16.0)),
        dtype=np.float32,
    )
    sketch_fine = dodge_blend(g_arr, inv_blur_fine)
    sketch_med = dodge_blend(g_arr, inv_blur_med)
    # Blend fine + medium strokes for rich artist-grade pencil line definition
    pencil = 0.58 * sketch_fine + 0.42 * sketch_med
    # Contrast stretch for crisp dark graphite on clean white paper
    pencil = np.clip((pencil - 175.0) * 2.6 + 195.0, 18.0, 255.0)

    # 2. Subtle directional diagonal graphite hatching inside genuinely dark areas (centers, burgundy/red, shadow)
    yy, xx = np.mgrid[0:H, 0:W]
    hatch_1 = ((xx + yy) % 7) < 1
    hatch_2 = ((xx - yy) % 9) < 1
    dark_zone = np.logical_and(fg_hi, g_arr < 95.0)
    mid_dark_zone = np.logical_and(fg_hi, (g_arr >= 95.0) & (g_arr < 155.0))
    pencil = np.where(dark_zone & (hatch_1 | hatch_2), np.minimum(pencil, 58.0), pencil)
    pencil = np.where(mid_dark_zone & hatch_1, np.minimum(pencil, 138.0), pencil)

    # 3. Blend subtle crisp trace lines from red_boundary_thin_lines.png inside the silhouette
    trace_im = Image.open(trace_path).convert("L").resize((W, H), Image.Resampling.BILINEAR)
    trace_arr = np.array(trace_im, dtype=np.float32)
    pencil = np.where(fg_hi, np.minimum(pencil, 0.42 * trace_arr + 0.58 * pencil), 255.0)

    # 4. Crisp silky-smooth outer black pencil border around the entire silhouette
    fp = np.pad(fg_hi, 2, mode="constant")
    er = np.ones_like(fg_hi)
    dil = np.zeros_like(fg_hi)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dx * dx + dy * dy <= 5:
                sub = fp[2 + dy : 2 + dy + H, 2 + dx : 2 + dx + W]
                er &= sub
                dil |= sub
    outer_border = np.logical_and(dil, ~er)
    pencil[outer_border] = 24.0
    pencil[~dil] = 255.0

    # Slight warm graphite tone (natural HB/2B pencil tint)
    p_rgb = np.stack(
        [
            np.clip(pencil * 0.99, 0, 255),
            np.clip(pencil * 0.99, 0, 255),
            np.clip(pencil * 1.00, 0, 255),
        ],
        axis=-1,
    ).astype(np.uint8)
    pencil_im = Image.fromarray(p_rgb, "RGB")
    pencil_p = out_dir / "exact_pencil_drawing.png"
    pencil_im.save(pencil_p)

    # 3-panel comparison sheet: Original PNG | Trace Base | Exact Pencil Drawing
    tw, th = 420, 820
    sheet = Image.new("RGB", (tw * 3, th), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    panels = [
        ("1. YOUR ORIGINAL PNG", rgb_hi),
        ("2. TRACE BASE (RED/WHITE EDGES)", Image.open(trace_path).convert("RGB")),
        ("3. EXACT UNIQUE PENCIL DRAWING", pencil_im),
    ]
    for i, (label, pim) in enumerate(panels):
        sc = min((tw - 20) / pim.width, (th - 56) / pim.height)
        nw, nh = max(1, int(pim.width * sc)), max(1, int(pim.height * sc))
        res = pim.resize((nw, nh), Image.Resampling.LANCZOS)
        sheet.paste(res, (i * tw + (tw - nw) // 2, 36 + (th - 46 - nh) // 2))
        draw.rectangle([i * tw, 0, (i + 1) * tw, 30], fill=(22, 26, 32))
        draw.text((i * tw + 12, 9), label, fill=(246, 248, 252), font=font)

    sheet_p = out_dir / "pencil_drawing_review_sheet.png"
    sheet.save(sheet_p)
    print(f"SAVED: {pencil_p} | {sheet_p}")


def main() -> None:
    parser = argparse.ArgumentParser(description="High-quality unique graphite pencil drawing renderer.")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    run(args.reference, args.trace, args.output_dir)


if __name__ == "__main__":
    main()
