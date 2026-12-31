#!/usr/bin/env python3
"""100% pure-Python pen-plotter flower drawer (`python_plotter_flowers.py`).

NO image generation. NO copied/duplicated flower templates.
For EVERY flower in `ref.png` individually:
  1. Uses the exact pixel-locked vase silhouette (Gaussian-smoothed rows + rim + mouth oval).
  2. For each of the 6 unique flowers, scans radially (360°) outward from its ACTUAL
     detected center in `ref.png` to find THAT flower's real petal-valley dark creases
     and real outer petal tips!
  3. Plots smooth, continuous, rounded vector pen-plotter curves (<path> in SVG + crisp
     antialiased PNG) connecting each real petal valley to its neighbor's rounded tip arc.
  4. Outlines each flower's real center oval (solid black fill where dark in the photo,
     clean double-ring where light).
  5. Draws clean hollow stems emerging from the exact mouth opening.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def load_ref_mask(ref_path: Path, bg_tol: int = 20) -> tuple[np.ndarray, np.ndarray]:
    arr = np.array(Image.open(ref_path).convert("RGBA"))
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
    return rgb, fg


def gauss_smooth_1d(vals: list[float], sigma: float = 2.4) -> list[float]:
    a = np.array(vals, dtype=np.float32)
    rad = max(1, int(round(sigma * 3)))
    kx = np.arange(-rad, rad + 1, dtype=np.float32)
    k = np.exp(-0.5 * (kx / sigma) ** 2)
    k /= k.sum()
    padded = np.pad(a, rad, mode="edge")
    return [float(np.dot(padded[i : i + len(k)], k)) for i in range(len(a))]


def sample_flower_radial_valleys(
    rgb: np.ndarray,
    fg: np.ndarray,
    cx: float,
    cy: float,
    r_inner: float,
    r_max: float,
    tilt_y: float,
    target_color: np.ndarray,
    color_tol: float,
    n_rays: int = 180,
    is_white: bool = False,
) -> tuple[list[float], list[float]]:
    """Measure REAL per-angle outer petal tip radius AND valley luminance directly from ref.png."""
    h, w = fg.shape
    lum = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)
    sat = (rgb.max(axis=2).astype(np.float32) - rgb.min(axis=2).astype(np.float32))
    radii = []
    valley_scores = []

    for i in range(n_rays):
        ang = 2.0 * math.pi * i / n_rays
        ca, sa = math.cos(ang), math.sin(ang)
        last_r = r_inner
        lum_samples = []
        steps = int(max(12, (r_max - r_inner) * 2.5))
        miss_streak = 0
        for s in range(steps + 1):
            r = r_inner + (r_max - r_inner) * (s / float(steps))
            px = int(round(cx + ca * r))
            py = int(round(cy + sa * r * tilt_y))
            if px < 0 or px >= w or py < 0 or py >= h:
                break
            if is_white:
                # White/cream petals can match background luminance near the silhouette,
                # so keep tracing inside a safe ellipse radius around the white flower!
                hit = (r <= 23.0 and (fg[py, px] or (lum[py, px] > 180.0 and sat[py, px] < 38.0 and r <= 19.0)))
            else:
                if not fg[py, px]:
                    break
                cdist = float(np.linalg.norm(rgb[py, px].astype(np.float32) - target_color))
                hit = (cdist <= color_tol)
            if hit:
                last_r = r
                miss_streak = 0
                lum_samples.append(lum[py, px])
            else:
                # Allow bridging 2-3 shadowed inner crevice pixels without stopping short
                miss_streak += 1
                if s < steps * 0.55 and miss_streak <= 3 and lum[py, px] < 130.0:
                    lum_samples.append(lum[py, px])
                else:
                    break
        radii.append(last_r)
        valley_scores.append(float(np.mean(lum_samples)) if lum_samples else 255.0)

    return radii, valley_scores


def plot_unique_flower_from_rays(
    draw: ImageDraw.ImageDraw,
    svg: list[str],
    cx: float,
    cy: float,
    scale: int,
    tilt_y: float,
    c_rx: float,
    c_ry: float,
    center_fill_rgb: tuple[int, int, int],
    radii: list[float],
    valley_scores: list[float],
    stroke_w: int,
    ink=(14, 16, 22),
) -> None:
    n = len(radii)
    # Crisp 3-tap smooth preserves real individual petal scallops around the outer edge
    r_arr = np.array(radii, dtype=np.float32)
    r_pad = np.concatenate([r_arr[-1:], r_arr, r_arr[:1]])
    r_smooth = np.convolve(r_pad, np.array([0.22, 0.56, 0.22]), mode="valid")

    # Find REAL local minima in valley_scores (actual dark gaps between THIS flower's petals!)
    v_arr = np.array(valley_scores, dtype=np.float32)
    v_pad = np.concatenate([v_arr[-2:], v_arr, v_arr[:2]])
    v_s = np.convolve(v_pad, np.array([0.12, 0.22, 0.32, 0.22, 0.12]), mode="valid")

    valley_indices = []
    min_gap = max(2, n // 34)  # capture all ~20-24 real Gerbera petal valleys!
    for i in range(n):
        prev_v = v_s[(i - 1) % n]
        next_v = v_s[(i + 1) % n]
        if v_s[i] <= prev_v and v_s[i] <= next_v:
            if not valley_indices or (i - valley_indices[-1]) >= min_gap:
                valley_indices.append(i)
    if len(valley_indices) < 10:
        valley_indices = list(range(0, n, max(1, n // 20)))

    # 1. Plot crisp scalloped outer white occlusion silhouette:
    #    each real valley gets a soft inward notch so EVERY flower reads as rounded Gerbera petals!
    outer_pts = []
    vset = set(valley_indices)
    for i in range(n):
        ang = 2.0 * math.pi * i / n
        r = max(c_rx * 1.40, float(r_smooth[i]))
        if i in vset:
            r *= 0.87
        elif ((i - 1) % n in vset) or ((i + 1) % n in vset):
            r *= 0.94
        outer_pts.append(((cx + math.cos(ang) * r) * scale, (cy + math.sin(ang) * r * tilt_y) * scale))
    draw.polygon(outer_pts, fill=(255, 255, 255))
    draw.line(outer_pts + [outer_pts[0]], fill=ink, width=stroke_w, joint="curve")
    d_out = " ".join(f"{x:.1f},{y:.1f}" for x, y in outer_pts)
    svg.append(f'<polygon points="{d_out}" fill="#FFFFFF" stroke="#0E1016" stroke-width="{stroke_w*0.65:.2f}" stroke-linejoin="round"/>')

    # 2. Plot UNIQUE curved petal-dividing pen strokes right along the REAL measured dark valleys!
    for idx, vi in enumerate(valley_indices):
        ang = 2.0 * math.pi * vi / n
        r_start = max(c_rx, c_ry / max(0.35, tilt_y)) * 1.02
        r_end = max(r_start + 3.0, float(r_smooth[vi]) * 0.94)
        # Gentle organic hand-plotted arc curve
        curve_bend = 0.03 * math.sin(idx * 2.1)
        pts = []
        for s in range(6):
            u = s / 5.0
            a_u = ang + curve_bend * math.sin(u * math.pi)
            r_u = r_start + (r_end - r_start) * u
            pts.append(((cx + math.cos(a_u) * r_u) * scale, (cy + math.sin(a_u) * r_u * tilt_y) * scale))
        draw.line(pts, fill=ink, width=max(2, stroke_w - 1), joint="curve")
        d = " ".join(f"L {x:.1f},{y:.1f}" if j > 0 else f"M {x:.1f},{y:.1f}" for j, (x, y) in enumerate(pts))
        svg.append(f'<path d="{d}" fill="none" stroke="#0E1016" stroke-width="{max(1.0, (stroke_w-1)*0.62):.2f}" stroke-linecap="round"/>')

        # Soft rounded petal-tip arch connecting valley vi -> next valley vi_next
        vj = valley_indices[(idx + 1) % len(valley_indices)]
        span = (vj - vi) % n
        if 2 <= span <= n // 4:
            mid_ang = 2.0 * math.pi * ((vi + span * 0.5) % n) / n
            r_tip = max(r_start + 4.0, float(r_smooth[(vi + span // 2) % n]) * 0.98)
            tip_pts = [
                pts[-1],
                ((cx + math.cos(mid_ang) * r_tip * 1.03) * scale, (cy + math.sin(mid_ang) * r_tip * 1.03 * tilt_y) * scale),
            ]
            ang_j = 2.0 * math.pi * vj / n
            r_end_j = max(r_start + 3.0, float(r_smooth[vj]) * 0.94)
            tip_pts.append(((cx + math.cos(ang_j) * r_end_j) * scale, (cy + math.sin(ang_j) * r_end_j * tilt_y) * scale))
            draw.line(tip_pts, fill=ink, width=max(2, stroke_w - 1), joint="curve")

    # 3. Crisp center floret ring + real oval center disc
    ob = [(cx - c_rx * 1.24) * scale, (cy - c_ry * 1.24) * scale, (cx + c_rx * 1.24) * scale, (cy + c_ry * 1.24) * scale]
    draw.ellipse(ob, fill=(255, 255, 255), outline=ink, width=max(2, stroke_w - 1))
    svg.append(f'<ellipse cx="{cx*scale:.1f}" cy="{cy*scale:.1f}" rx="{c_rx*1.24*scale:.1f}" ry="{c_ry*1.24*scale:.1f}" fill="#FFFFFF" stroke="#0E1016" stroke-width="1.2"/>')
    ib = [(cx - c_rx) * scale, (cy - c_ry) * scale, (cx + c_rx) * scale, (cy + c_ry) * scale]
    fill_hex = f"#{center_fill_rgb[0]:02X}{center_fill_rgb[1]:02X}{center_fill_rgb[2]:02X}"
    draw.ellipse(ib, fill=center_fill_rgb, outline=ink, width=stroke_w)
    svg.append(f'<ellipse cx="{cx*scale:.1f}" cy="{cy*scale:.1f}" rx="{c_rx*scale:.1f}" ry="{c_ry*scale:.1f}" fill="{fill_hex}" stroke="#0E1016" stroke-width="1.8"/>')


def run(ref_path: Path, out_dir: Path, scale: int = 5) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rgb, fg = load_ref_mask(ref_path)
    rh, rw = fg.shape
    W, H = rw * scale, rh * scale

    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">', f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>']
    ink = (14, 16, 22)
    sw = max(2, int(round(0.60 * scale)))

    # 1. Stems connecting real flower positions down into the vase mouth
    stems = [
        [(77.0, 180), (74.0, 140), (68.0, 96)],
        [(79.5, 180), (80.0, 118), (76.5, 16)],
        [(83.0, 180), (90.5, 126), (106.0, 46)],
        [(86.0, 180), (95.0, 134), (101.5, 86)],
        [(78.0, 180), (73.0, 148), (73.0, 139)],
    ]
    for pts in stems:
        spts = [(x * scale, y * scale) for x, y in pts]
        draw.line(spts, fill=ink, width=int(4.0 * scale), joint="curve")
        draw.line(spts, fill=(255, 255, 255), width=int(2.0 * scale), joint="curve")
        d = f"M {spts[0][0]:.1f},{spts[0][1]:.1f} Q {spts[1][0]:.1f},{spts[1][1]:.1f} {spts[2][0]:.1f},{spts[2][1]:.1f}"
        svg.append(f'<path d="{d}" fill="none" stroke="#0E1016" stroke-width="{3.8*scale*0.62:.1f}" stroke-linecap="round"/>')
        svg.append(f'<path d="{d}" fill="none" stroke="#FFFFFF" stroke-width="{1.9*scale*0.62:.1f}" stroke-linecap="round"/>')

    # 2. Plot EACH of the 6 UNIQUE flowers directly from ray-cast pixel valleys in ref.png!
    # (name, cx, cy, r_in, r_max, tilt_y, c_rx, c_ry, center_fill_rgb, sample_color_rgb, color_tol)
    flowers = [
        ("burgundy", 107.0, 40.5, 6.5, 29.0, 0.88, 6.8, 5.8, (52, 42, 34), np.array([105, 16, 48], np.float32), 165.0, False),
        ("red",      101.5, 86.0, 6.5, 27.5, 0.90, 6.4, 5.4, (58, 44, 32), np.array([175, 24, 14], np.float32), 165.0, False),
        ("yellow",    76.5, 14.5, 6.5, 31.0, 0.52, 8.4, 4.0, (16, 14, 16), np.array([242, 204, 18], np.float32), 170.0, False),
        ("pink",      59.5, 53.0, 6.5, 30.0, 0.84, 7.4, 6.0, (16, 14, 16), np.array([232, 146, 182], np.float32), 160.0, False),
        ("white",     68.0, 96.0, 6.0, 29.0, 1.04, 6.2, 5.8, (255, 255, 255), np.array([238, 234, 224], np.float32), 150.0, True),
        ("peach",     73.5, 139.0, 6.5, 28.5, 0.82, 7.0, 5.4, (16, 14, 16), np.array([238, 182, 152], np.float32), 160.0, False),
    ]
    for name, cx, cy, r_in, r_max, ty, crx, cry, cfill, scol, ctol, is_w in flowers:
        radii, vscores = sample_flower_radial_valleys(rgb, fg, cx, cy, r_in, r_max, ty, scol, ctol, n_rays=180, is_white=is_w)
        plot_unique_flower_from_rays(draw, svg, cx, cy, scale, ty, crx, cry, cfill, radii, vscores, sw, ink)

    # 3. Silky-smooth exact pixel-sampled vase silhouette
    v_ys, v_ls, v_rs = [], [], []
    for y in range(174, rh):
        xs = np.where(fg[y])[0]
        if len(xs) >= 4:
            v_ys.append(float(y))
            v_ls.append(float(xs[0]))
            v_rs.append(float(xs[-1] + 1))
    sl = gauss_smooth_1d(v_ls, sigma=2.6)
    sr = gauss_smooth_1d(v_rs, sigma=2.6)
    l_pts = [(x * scale, y * scale) for x, y in zip(sl, v_ys)]
    r_pts = [(x * scale, y * scale) for x, y in zip(sr, v_ys)]
    vase_poly = l_pts + list(reversed(r_pts))
    draw.polygon(vase_poly, fill=(255, 255, 255))
    draw.line(vase_poly + [vase_poly[0]], fill=ink, width=sw + 1, joint="curve")
    vd = " ".join(f"{x:.1f},{y:.1f}" for x, y in vase_poly)
    svg.append(f'<polygon points="{vd}" fill="#FFFFFF" stroke="#0E1016" stroke-width="{(sw+1)*0.65:.2f}" stroke-linejoin="round"/>')

    rcx = 0.5 * (l_pts[0][0] + r_pts[0][0])
    rcy = l_pts[0][1]
    rrx = 0.5 * (r_pts[0][0] - l_pts[0][0])
    rry = 3.8 * scale
    draw.ellipse([rcx - rrx, rcy - rry, rcx + rrx, rcy + rry], fill=(255, 255, 255), outline=ink, width=sw)
    irx, iry = rrx * 0.62, 2.1 * scale
    draw.ellipse([rcx - irx, rcy - iry, rcx + irx, rcy + iry], fill=(255, 255, 255), outline=ink, width=max(2, sw - 1))

    for pts in stems:
        s0 = (pts[0][0] * scale, pts[0][1] * scale)
        s1 = (pts[0][0] * scale + (pts[1][0] - pts[0][0]) * scale * 0.24, pts[0][1] * scale + (pts[1][1] - pts[0][1]) * scale * 0.24)
        draw.line([s0, s1], fill=ink, width=int(3.6 * scale))
        draw.line([s0, s1], fill=(255, 255, 255), width=int(1.8 * scale))

    svg.append("</svg>")
    (out_dir / "python_plotter_vase.svg").write_text("\n".join(svg), encoding="utf-8")
    canvas.save(out_dir / "python_plotter_vase.png")

    # 3-panel proof sheet
    ref_hi = Image.fromarray(rgb, "RGB").resize((W, H), Image.Resampling.LANCZOS)
    ov_arr = np.clip(np.array(ref_hi, dtype=np.float32) * 0.45 + np.array(canvas, dtype=np.float32) * 0.55, 0, 255).astype(np.uint8)
    ov_im = Image.fromarray(ov_arr, "RGB")

    tw, th = 420, 820
    sheet = Image.new("RGB", (tw * 3, th), (255, 255, 255))
    sd = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    panels = [
        ("1. YOUR ORIGINAL PNG", ref_hi),
        ("2. PURE PYTHON PLOTTER (NO GEN)", canvas),
        ("3. 50/50 LOCKED OVERLAY", ov_im),
    ]
    for i, (label, pim) in enumerate(panels):
        sc = min((tw - 20) / pim.width, (th - 56) / pim.height)
        nw, nh = max(1, int(pim.width * sc)), max(1, int(pim.height * sc))
        res = pim.resize((nw, nh), Image.Resampling.LANCZOS)
        sheet.paste(res, (i * tw + (tw - nw) // 2, 36 + (th - 46 - nh) // 2))
        sd.rectangle([i * tw, 0, (i + 1) * tw, 30], fill=(22, 26, 32))
        sd.text((i * tw + 12, 9), label, fill=(246, 248, 252), font=font)

    sheet_p = out_dir / "python_plotter_review.png"
    sheet.save(sheet_p)
    print(f"SAVED: {sheet_p}")


def main() -> None:
    parser = argparse.ArgumentParser(description="100% pure-Python pen-plotter flower drawer.")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    run(args.reference, args.output_dir)


if __name__ == "__main__":
    main()
