#!/usr/bin/env python3
"""Step 1 — Clean, smooth, continuous vector-style line drawing tracer (NO 3D yet).

Renders an antialiased high-resolution (4x) line drawing PNG + overlay directly from
the reference PNG:
  - Smooth continuous solid black outer border (zero dot-dot pixels)
  - Clean definite inner contour lines for rim, flower boundaries, centers, stems
Pure NumPy + Pillow.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def smooth_binary_mask(mask: np.ndarray, upscale: int = 4, blur_radius: float = 1.6) -> np.ndarray:
    """Upscale and Gaussian-threshold to turn jagged low-res pixels into smooth curves."""
    h, w = mask.shape
    im = Image.fromarray((mask.astype(np.uint8) * 255), "L")
    im_hi = im.resize((w * upscale, h * upscale), Image.Resampling.BICUBIC)
    im_hi = im_hi.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return np.array(im_hi) > 128


def morph_outline(mask: np.ndarray, thickness: int = 2) -> np.ndarray:
    out = mask.copy()
    er = mask.copy()
    for dy in range(-thickness, thickness + 1):
        for dx in range(-thickness, thickness + 1):
            if dx == 0 and dy == 0:
                continue
            if dx * dx + dy * dy > thickness * thickness + 1:
                continue
            sh = np.zeros_like(mask)
            sy0, sy1 = max(0, dy), mask.shape[0] + min(0, dy)
            sx0, sx1 = max(0, dx), mask.shape[1] + min(0, dx)
            dy0, dy1 = max(0, -dy), mask.shape[0] + min(0, -dy)
            dx0, dx1 = max(0, -dx), mask.shape[1] + min(0, -dx)
            sh[dy0:dy1, dx0:dx1] = mask[sy0:sy1, sx0:sx1]
            out |= sh
            er &= sh
    return np.logical_and(out, ~er)


def trace_step1_clean(ref_path: Path, out_dir: Path, upscale: int = 4, bg_tol: int = 20) -> None:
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

    # 1. Smooth continuous outer black border
    fg_hi = smooth_binary_mask(fg, upscale=upscale, blur_radius=2.0)
    outer_hi = morph_outline(fg_hi, thickness=2)

    # 2. Clean definite inner curves (quantized luminance/color regions -> smooth edges, NO dot-dot noise!)
    hi_h, hi_w = fg_hi.shape
    rgb_hi = Image.fromarray(rgb, "RGB").resize((hi_w, hi_h), Image.Resampling.BICUBIC)
    gray_hi = np.array(rgb_hi.convert("L").filter(ImageFilter.GaussianBlur(radius=3.2)), dtype=np.float32)

    gx = np.abs(gray_hi[:, 2:] - gray_hi[:, :-2]) * 0.5
    gy = np.abs(gray_hi[2:, :] - gray_hi[:-2, :]) * 0.5
    mag = np.zeros_like(gray_hi)
    mag[1:-1, 1:-1] = np.hypot(gx[1:-1, :], gy[:, 1:-1])

    # Keep only strong, clean structural boundaries inside the silhouette
    eroded_fg = ~morph_outline(~fg_hi, thickness=0)
    inner_edge = np.logical_and(mag >= 8.5, fg_hi)
    # Remove tiny isolated specks via simple 3x3 neighbor count
    pad = np.pad(inner_edge.astype(np.uint8), 2, mode="constant")
    nb = np.zeros_like(inner_edge, dtype=np.uint8)
    for dy in range(5):
        for dx in range(5):
            nb += pad[dy : dy + hi_h, dx : dx + hi_w]
    inner_clean = np.logical_and(inner_edge, nb >= 10)

    # Compose crisp white-background drawing
    canvas = np.full((hi_h, hi_w, 3), 255, dtype=np.uint8)
    canvas[inner_clean] = [70, 76, 86]
    canvas[outer_hi] = [10, 12, 16]
    line_p = out_dir / "step1_clean_lines.png"
    Image.fromarray(canvas, "RGB").save(line_p)

    # Side-by-side comparison: Reference | Clean Lines | Overlay
    ref_hi_arr = np.array(rgb_hi)
    ov = np.clip(ref_hi_arr.astype(np.float32) * 0.55 + 255.0 * 0.45, 0, 255).astype(np.uint8)
    ov[inner_clean] = [30, 80, 210]
    ov[outer_hi] = [10, 12, 16]
    ov_p = out_dir / "step1_overlay.png"
    Image.fromarray(ov, "RGB").save(ov_p)

    tw, th = 380, 720
    sheet = Image.new("RGB", (tw * 3, th), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    panels = [
        ("1. ORIGINAL PNG", rgb_hi),
        ("2. STEP 1 CLEAN LINES (NO 3D)", Image.fromarray(canvas, "RGB")),
        ("3. ALIGNMENT OVERLAY", Image.fromarray(ov, "RGB")),
    ]
    for i, (label, pim) in enumerate(panels):
        sc = min((tw - 20) / pim.width, (th - 52) / pim.height)
        nw, nh = max(1, int(pim.width * sc)), max(1, int(pim.height * sc))
        res = pim.resize((nw, nh), Image.Resampling.LANCZOS)
        sheet.paste(res, (i * tw + (tw - nw) // 2, 34 + (th - 42 - nh) // 2))
        draw.rectangle([i * tw, 0, (i + 1) * tw, 30], fill=(22, 26, 32))
        draw.text((i * tw + 10, 9), label, fill=(246, 248, 252), font=font)

    sheet_p = out_dir / "step1_review_sheet.png"
    sheet.save(sheet_p)
    print(f"STEP 1 SAVED: {line_p} | {sheet_p}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1: Clean smooth line drawing (no 3D yet).")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    trace_step1_clean(args.reference, args.output_dir)


if __name__ == "__main__":
    main()
