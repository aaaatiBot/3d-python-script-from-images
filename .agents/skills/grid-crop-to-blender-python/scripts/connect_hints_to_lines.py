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

    # Multi-scale dark-area hints + fine petal creases + chroma overlap boundaries!
    # 1. Fine scale (radius=3.5): captures individual petal grooves & overlapping tips
    blur_fine = np.array(Image.fromarray(lum_hi.astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(radius=3.5)), dtype=np.float32)
    fine_valleys = np.logical_and(fg_hi, (blur_fine - lum_hi) > 5.0)
    # 2. Medium scale (radius=9.0): major crevices, stems, center rings
    blur_local = np.array(Image.fromarray(lum_hi.astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(radius=9.0)), dtype=np.float32)
    dark_valleys = np.logical_and(fg_hi, (blur_local - lum_hi) > 7.5)
    # 3. Absolute dark flower centers + inner vase mouth opening
    dark_centers = np.logical_and(fg_hi, lum_hi < 72.0)
    center_edges = morph_boundary(dark_centers, r=2)

    # 4. Fine & medium luminance/color ridge boundaries (captures cream/white & yellow petals clearly!)
    def multi_grad(channel_arr, rad, thresh):
        b = np.array(Image.fromarray(channel_arr, "L").filter(ImageFilter.GaussianBlur(radius=rad)), dtype=np.float32)
        return np.hypot(np.gradient(b, axis=1), np.gradient(b, axis=0)) > thresh

    g_fine = (
        multi_grad(rgb_hi[..., 0], 1.4, 4.8)
        | multi_grad(rgb_hi[..., 1], 1.4, 4.8)
        | multi_grad(rgb_hi[..., 2], 1.4, 4.8)
    )
    g_med = (
        multi_grad(rgb_hi[..., 0], 3.0, 5.2)
        | multi_grad(rgb_hi[..., 1], 3.0, 5.2)
        | multi_grad(rgb_hi[..., 2], 3.0, 5.2)
    )
    chroma_edge = np.logical_and(fg_hi, g_fine | g_med)

    # Combine primary structure (medium valleys + center edges + medium color edges)
    primary_hints = np.logical_and(erode(fg_hi, 1), dark_valleys | center_edges | (fg_hi & g_med))
    primary_bridged = erode(dilate(primary_hints, r=3), r=2)
    primary_skel = zhang_suen_thin(primary_bridged, max_iter=20)
    primary_lines = dilate(primary_skel, r=1)

    # Secondary fine detail lines (every petal crease, subtle vase rim/shading curve)
    detail_hints = np.logical_and(erode(fg_hi, 1), fine_valleys | chroma_edge)
    detail_bridged = erode(dilate(detail_hints, r=2), r=2)
    detail_skel = zhang_suen_thin(detail_bridged, max_iter=16)

    # Compose silky-smooth two-weight pen-ink drawing
    combined_hints = primary_hints | detail_hints
    drawing = np.full((H, W, 3), 255, dtype=np.uint8)
    drawing[detail_skel] = [68, 72, 82]
    drawing[primary_lines] = [18, 22, 28]
    # Keep upper bouquet outer border directly from smooth mask; replace lower vase with silky curve!
    y_vase_split = int(round(174 * upscale))
    upper_border = outer_border.copy()
    upper_border[y_vase_split:, :] = False
    drawing[upper_border] = [8, 10, 14]

    draw_im = Image.fromarray(drawing, "RGB")
    # Antialias slightly then gently sharpen ink strokes for steady-hand pen smoothness
    draw_im = draw_im.filter(ImageFilter.GaussianBlur(radius=0.55))
    d_arr = np.array(draw_im, dtype=np.float32)
    d_arr = np.clip((d_arr - 210.0) * 1.45 + 210.0, 0.0, 255.0).astype(np.uint8)
    draw_im = Image.fromarray(d_arr, "RGB")

    # Draw ultra-smooth vase silhouette curve directly from ref.png rows (zero stair-steps!)
    pen = ImageDraw.Draw(draw_im)
    v_ys, v_ls, v_rs = [], [], []
    for y in range(174, rh):
        xs = np.where(fg[y])[0]
        if len(xs) >= 4:
            v_ys.append(float(y))
            v_ls.append(float(xs[0]))
            v_rs.append(float(xs[-1] + 1))
    if len(v_ys) >= 6:
        def gauss_smooth_1d(vals: list[float], sigma: float = 2.4) -> list[float]:
            a = np.array(vals, dtype=np.float32)
            rad = int(round(sigma * 3))
            kx = np.arange(-rad, rad + 1, dtype=np.float32)
            k = np.exp(-0.5 * (kx / sigma) ** 2)
            k /= k.sum()
            padded = np.pad(a, rad, mode="edge")
            return [float(np.dot(padded[i : i + len(k)], k)) for i in range(len(a))]

        sl = gauss_smooth_1d(v_ls, sigma=2.6)
        sr = gauss_smooth_1d(v_rs, sigma=2.6)
        l_pts = [(x * upscale, y * upscale) for x, y in zip(sl, v_ys)]
        r_pts = [(x * upscale, y * upscale) for x, y in zip(sr, v_ys)]
        vase_poly = l_pts + list(reversed(r_pts))
        pen.polygon(vase_poly, fill=(255, 255, 255))
        pen.line(vase_poly + [vase_poly[0]], fill=(10, 12, 16), width=max(3, upscale), joint="curve")
        # Clean rim oval + subtle mouth opening ellipse
        rcx = 0.5 * (l_pts[0][0] + r_pts[0][0])
        rcy = l_pts[0][1]
        rrx = 0.5 * (r_pts[0][0] - l_pts[0][0])
        rry = 3.6 * upscale
        pen.ellipse([rcx - rrx, rcy - rry, rcx + rrx, rcy + rry], fill=(255, 255, 255), outline=(10, 12, 16), width=max(2, upscale - 1))
        irx, iry = rrx * 0.62, 2.0 * upscale
        pen.ellipse([rcx - irx, rcy - iry, rcx + irx, rcy + iry], fill=(255, 255, 255), outline=(28, 32, 38), width=max(2, upscale - 2))

    drawing = np.array(draw_im)
    draw_im.save(out_dir / "connected_hint_lines.png")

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
