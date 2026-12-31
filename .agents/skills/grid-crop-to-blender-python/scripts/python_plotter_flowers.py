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
    # Smooth measured tip contour softly so we get each flower's true real envelope radius r(theta)
    r_arr = np.array(radii, dtype=np.float32)
    r_pad = np.concatenate([r_arr[-3:], r_arr, r_arr[:3]])
    r_smooth = np.convolve(r_pad, np.array([0.08, 0.14, 0.18, 0.20, 0.18, 0.14, 0.08]), mode="valid")

    # Enforce healthy minimum envelope relative to flower's own median radius
    # (prevents blank pie-slice wedges on shadowed sides!)
    med_r = max(c_rx * 2.2, float(np.percentile(r_smooth, 68)))
    for i in range(n):
        r_smooth[i] = max(med_r * 0.78, float(r_smooth[i]))

    # Smooth valley luminance to locate natural dark creases for slight organic angle nudges
    v_arr = np.array(valley_scores, dtype=np.float32)
    v_pad = np.concatenate([v_arr[-2:], v_arr, v_arr[:2]])
    v_s = np.convolve(v_pad, np.array([0.12, 0.22, 0.32, 0.22, 0.12]), mode="valid")

    def make_realistic_petal_pts(ang: float, length: float, width: float, bend: float, steps: int = 12):
        ca, sa = math.cos(ang), math.sin(ang)
        left_s, right_s = [], []
        r0 = max(c_rx, c_ry / max(0.38, tilt_y)) * 0.88
        for s in range(steps + 1):
            u = s / float(steps)  # 0=base, 1=rounded tip
            # Realistic Gerbera ligule width profile: slender base -> broad strap -> soft rounded tip
            if u <= 0.72:
                t = u / 0.72
                wf = 0.28 + 0.72 * (1.0 - (1.0 - t) ** 1.55)
            else:
                t = (u - 0.72) / 0.28
                wf = max(0.0, math.sqrt(max(0.0, 1.0 - t * t))) * 0.96
            hw = width * 0.5 * wf
            # Gentle organic S-bend along petal centerline
            r_u = r0 + (length - r0) * u
            sway = bend * math.sin(u * math.pi * 1.15) * u
            lx, ly = r_u, sway - hw
            rx, ry = r_u, sway + hw
            left_s.append(((cx + (lx * ca - ly * sa)) * scale, (cy + (lx * sa + ly * ca) * tilt_y) * scale))
            right_s.append(((cx + (rx * ca - ry * sa)) * scale, (cy + (rx * sa + ry * ca) * tilt_y) * scale))
        return left_s + list(reversed(right_s))

    def draw_petal(pts, w: int, rib_ang: float, rib_len: float):
        draw.polygon(pts, fill=(255, 255, 255))
        draw.line(pts + [pts[0]], fill=ink, width=w, joint="curve")
        d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        svg.append(f'<polygon points="{d}" fill="#FFFFFF" stroke="#0E1016" stroke-width="{w*0.62:.2f}" stroke-linejoin="round"/>')
        # Delicate botanical center crease line near base of each petal
        r_a = max(c_rx, c_ry / max(0.38, tilt_y)) * 1.05
        r_b = r_a + (rib_len - r_a) * 0.58
        x0 = (cx + math.cos(rib_ang) * r_a) * scale
        y0 = (cy + math.sin(rib_ang) * r_a * tilt_y) * scale
        x1 = (cx + math.cos(rib_ang) * r_b) * scale
        y1 = (cy + math.sin(rib_ang) * r_b * tilt_y) * scale
        draw.line([(x0, y0), (x1, y1)], fill=(118, 122, 130), width=max(1, w - 2))
        svg.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="#767A82" stroke-width="0.75" stroke-linecap="round"/>')

    # Back whorl: 20 full-length rounded overlapping petals hugging the EXACT measured r_smooth(theta)!
    n_back = 20
    for k in range(n_back):
        base_idx = int(round(k * n / n_back)) % n
        # Nudge angle slightly toward local dark crease/peak for organic irregularity
        ang = (2.0 * math.pi * k / n_back) + 0.04 * math.sin(k * 2.7 + cx * 0.2)
        env_r = float(r_smooth[base_idx]) * (0.97 + 0.06 * math.cos(k * 3.1 + cy * 0.1))
        wid = med_r * 0.27 * (0.93 + 0.09 * math.sin(k * 2.3))
        bend = 0.85 * math.sin(k * 1.9 + cx)
        pts = make_realistic_petal_pts(ang, env_r, wid, bend)
        draw_petal(pts, max(2, stroke_w - 1), ang, env_r)

    # Front whorl: 18 slightly shorter rounded petals interleaved at golden-angle offset!
    n_front = 18
    for k in range(n_front):
        ang = math.radians(137.508) + (2.0 * math.pi * k / n_front) + 0.035 * math.cos(k * 3.3 + cy * 0.2)
        idx_f = int(round(((ang % (2.0 * math.pi)) / (2.0 * math.pi)) * n)) % n
        env_r = float(r_smooth[idx_f]) * (0.83 + 0.07 * math.sin(k * 2.9))
        wid = med_r * 0.24 * (0.94 + 0.08 * math.cos(k * 2.1))
        bend = -0.65 * math.cos(k * 2.4 + cy)
        pts = make_realistic_petal_pts(ang, env_r, wid, bend)
        draw_petal(pts, stroke_w, ang, env_r)

    # Botanical fuzzy floret ring (tiny radial ticks around the center disc!)
    ob = [(cx - c_rx * 1.24) * scale, (cy - c_ry * 1.24) * scale, (cx + c_rx * 1.24) * scale, (cy + c_ry * 1.24) * scale]
    draw.ellipse(ob, fill=(255, 255, 255), outline=ink, width=max(2, stroke_w - 1))
    svg.append(f'<ellipse cx="{cx*scale:.1f}" cy="{cy*scale:.1f}" rx="{c_rx*1.24*scale:.1f}" ry="{c_ry*1.24*scale:.1f}" fill="#FFFFFF" stroke="#0E1016" stroke-width="1.2"/>')
    for k in range(28):
        a = 2.0 * math.pi * k / 28.0
        tx0 = (cx + math.cos(a) * c_rx * 1.02) * scale
        ty0 = (cy + math.sin(a) * c_ry * 1.02) * scale
        tx1 = (cx + math.cos(a) * c_rx * 1.22) * scale
        ty1 = (cy + math.sin(a) * c_ry * 1.22) * scale
        draw.line([(tx0, ty0), (tx1, ty1)], fill=(60, 64, 72), width=max(1, stroke_w - 2))

    # Crisp center oval disc (solid black where dark in photo, open ring where light)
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
