#!/usr/bin/env python3
"""Connect dark-area hints (red mask) directly to the exact outer PNG boundary (`connect_hints_to_lines.py`).

Instead of drawing a separate cartoon flower template, this traces the ACTUAL red
dark-hint regions (centers, petal crevices, shadows, stems), thins them into clean
1px centerlines, bridges short gaps smoothly, and connects them inside the exact
pixel-locked outer boundary.
Pure NumPy + Pillow.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def dilate(m: np.ndarray, r: int = 1) -> np.ndarray:
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx == 0 and dy == 0:
                continue
            s = np.zeros_like(m)
            sy0, sy1 = max(0, dy), m.shape[0] + min(0, dy)
            sx0, sx1 = max(0, dx), m.shape[1] + min(0, dx)
            dy0, dy1 = max(0, -dy), m.shape[0] + min(0, -dy)
            dx0, dx1 = max(0, -dx), m.shape[1] + min(0, -dx)
            s[dy0:dy1, dx0:dx1] = m[sy0:sy1, sx0:sx1]
            out |= s
    return out


def erode(m: np.ndarray, r: int = 1) -> np.ndarray:
    return ~dilate(~m, r)


def morph_boundary(m: np.ndarray, r: int = 1) -> np.ndarray:
    return np.logical_and(m, ~erode(m, r))


def zhang_suen_thin(binary: np.ndarray, max_iter: int = 20) -> np.ndarray:
    """Fast vectorized-friendly morphological thinning into clean connected 1px lines."""
    img = binary.astype(np.uint8).copy()
    h, w = img.shape
    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            p = img
            p2 = np.pad(p, 1)[0:h, 1 : w + 1]
            p3 = np.pad(p, 1)[0:h, 2 : w + 2]
            p4 = np.pad(p, 1)[1 : h + 1, 2 : w + 2]
            p5 = np.pad(p, 1)[2 : h + 2, 2 : w + 2]
            p6 = np.pad(p, 1)[2 : h + 2, 1 : w + 1]
            p7 = np.pad(p, 1)[2 : h + 2, 0:w]
            p8 = np.pad(p, 1)[1 : h + 1, 0:w]
            p9 = np.pad(p, 1)[0:h, 0:w]

            nb = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            trans = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                cond = (p == 1) & (nb >= 2) & (nb <= 6) & (trans == 1) & ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                cond = (p == 1) & (nb >= 2) & (nb <= 6) & (trans == 1) & ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)

            cond[0, :] = cond[-1, :] = cond[:, 0] = cond[:, -1] = False
            if np.any(cond):
                img[cond] = 0
                changed = True
        if not changed:
            break
    return img.astype(bool)


def run(ref_path: Path, out_dir: Path, upscale: int = 4, bg_tol: int = 20) -> None:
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

    # Upscale cleanly first so curves flow smoothly
    fg_hi = np.array(Image.fromarray((fg.astype(np.uint8) * 255), "L").resize((W, H), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(1.5))) > 128
    rgb_hi = np.array(Image.fromarray(rgb, "RGB").resize((W, H), Image.Resampling.BICUBIC))
    lum_hi = (0.2126 * rgb_hi[..., 0] + 0.7152 * rgb_hi[..., 1] + 0.0722 * rgb_hi[..., 2]).astype(np.float32)

    # Exact outer boundary (bold solid continuous black line)
    outer_border = morph_boundary(fg_hi, r=2)

    # Dark-area hints (red mask matching what user saw!)
    blur_local = np.array(Image.fromarray(lum_hi.astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(radius=9.0)), dtype=np.float32)
    # Dark valleys (petal crevices, dark centers, stem lines)
    dark_valleys = np.logical_and(fg_hi, (blur_local - lum_hi) > 10.0)
    # Absolute dark flower centers (rim contour of each dark center blob)
    dark_centers = np.logical_and(fg_hi, lum_hi < 68.0)
    center_edges = morph_boundary(dark_centers, r=2)

    # Also detect color-change boundaries between overlapping different-colored flowers
    blur_r = np.array(Image.fromarray(rgb_hi[..., 0], "L").filter(ImageFilter.GaussianBlur(radius=2.2)), dtype=np.float32)
    blur_g = np.array(Image.fromarray(rgb_hi[..., 1], "L").filter(ImageFilter.GaussianBlur(radius=2.2)), dtype=np.float32)
    blur_b = np.array(Image.fromarray(rgb_hi[..., 2], "L").filter(ImageFilter.GaussianBlur(radius=2.2)), dtype=np.float32)
    grad_r = np.hypot(np.gradient(blur_r, axis=1), np.gradient(blur_r, axis=0))
    grad_g = np.hypot(np.gradient(blur_g, axis=1), np.gradient(blur_g, axis=0))
    grad_b = np.hypot(np.gradient(blur_b, axis=1), np.gradient(blur_b, axis=0))
    chroma_edge = np.logical_and(fg_hi, np.maximum(np.maximum(grad_r, grad_g), grad_b) > 7.5)

    # Combine dark valley hints + center edges + color boundaries inside the silhouette
    combined_hints = np.logical_and(erode(fg_hi, 1), dark_valleys | center_edges | chroma_edge)
    # Close tiny gaps so strokes connect smoothly!
    bridged = erode(dilate(combined_hints, r=2), r=2)
    # Thin to clean, connected 1-2px pen lines (like drawing directly along the hints!)
    skel = zhang_suen_thin(bridged, max_iter=18)
    inner_lines = dilate(skel, r=1)

    # Compose final connected line drawing (black outer border + crisp connected dark inner strokes)
    drawing = np.full((H, W, 3), 255, dtype=np.uint8)
    drawing[inner_lines] = [28, 32, 38]
    drawing[outer_border] = [10, 12, 16]
    Image.fromarray(drawing, "RGB").save(out_dir / "connected_hint_lines.png")

    # Build red hints visualization for side-by-side proof
    hint_vis = np.full((H, W, 3), 255, dtype=np.uint8)
    hint_vis[fg_hi] = [238, 240, 244]
    hint_vis[combined_hints] = [215, 45, 55]
    hint_vis[outer_border] = [12, 14, 18]

    # 50/50 locked overlay
    ov = np.clip(rgb_hi.astype(np.float32) * 0.45 + drawing.astype(np.float32) * 0.55, 0, 255).astype(np.uint8)

    tw, th = 360, 740
    sheet = Image.new("RGB", (tw * 4, th), (255, 255, 255))
    sd = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    panels = [
        ("1. YOUR ORIGINAL PNG", Image.fromarray(rgb_hi, "RGB")),
        ("2. BOUNDARY + DARK HINTS (RED)", Image.fromarray(hint_vis, "RGB")),
        ("3. CONNECTED HINT LINE DRAWING", Image.fromarray(drawing, "RGB")),
        ("4. 50/50 LOCKED OVERLAY", Image.fromarray(ov, "RGB")),
    ]
    for i, (label, pim) in enumerate(panels):
        sc = min((tw - 18) / pim.width, (th - 52) / pim.height)
        nw, nh = max(1, int(pim.width * sc)), max(1, int(pim.height * sc))
        res = pim.resize((nw, nh), Image.Resampling.LANCZOS)
        sheet.paste(res, (i * tw + (tw - nw) // 2, 34 + (th - 42 - nh) // 2))
        sd.rectangle([i * tw, 0, (i + 1) * tw, 30], fill=(22, 26, 32))
        sd.text((i * tw + 10, 9), label, fill=(246, 248, 252), font=font)

    sheet_p = out_dir / "connected_hint_review_sheet.png"
    sheet.save(sheet_p)
    print(f"SAVED: {sheet_p}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Connect dark-area hints directly to outer boundary.")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    run(args.reference, args.output_dir)


if __name__ == "__main__":
    main()
