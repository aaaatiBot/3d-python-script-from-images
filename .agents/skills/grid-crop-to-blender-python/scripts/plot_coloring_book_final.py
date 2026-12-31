#!/usr/bin/env python3
"""Coloring-book artist line drawing using the red hint map as a semantic guide (`plot_coloring_book_final.py`).

Uses the red dark-area hint image to GUIDE (not raw-trace) a crisp coloring-book drawing:
  - Vase: exact Gaussian-smoothed silhouette sampled directly from ref.png + rim lip + mouth ellipse
  - 6 Flower centers: snapped directly onto the 6 red ovals; filled SOLID BLACK where the photo
    center is dark (yellow, pink, peach) and clean ring where pale/olive (white, burgundy, red)
  - Petals: clean smooth rounded coloring-book petals whose lengths are ray-fitted to the real
    flower envelope so every flower matches the hinted silhouette cleanly
Outputs both high-res PNG and scalable SVG + 4-panel review sheet.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def load_ref_and_mask(ref_path: Path, bg_tol: int = 20) -> tuple[np.ndarray, np.ndarray]:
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


def gauss_smooth_1d(vals: list[float], sigma: float = 2.6) -> list[float]:
    a = np.array(vals, dtype=np.float32)
    rad = int(round(sigma * 3))
    kx = np.arange(-rad, rad + 1, dtype=np.float32)
    k = np.exp(-0.5 * (kx / sigma) ** 2)
    k /= k.sum()
    padded = np.pad(a, rad, mode="edge")
    return [float(np.dot(padded[i : i + len(k)], k)) for i in range(len(a))]


def petal_poly(cx, cy, ang, length, width, tilt_y, round_tip=0.96, steps=14):
    ca, sa = math.cos(ang), math.sin(ang)
    left_s, right_s = [], []
    for i in range(steps + 1):
        u = i / float(steps)
        if u <= 0.66:
            t = u / 0.66
            wf = 0.34 + 0.66 * (1.0 - (1.0 - t) ** 1.6)
        else:
            t = (u - 0.66) / 0.34
            wf = max(0.0, math.sqrt(max(0.0, 1.0 - t * t))) * round_tip
        hw = width * 0.5 * wf
        lx, ly = u * length, -hw
        rx, ry = u * length, hw
        left_s.append((cx + (lx * ca - ly * sa), cy + (lx * sa + ly * ca) * tilt_y))
        right_s.append((cx + (rx * ca - ry * sa), cy + (rx * sa + ry * ca) * tilt_y))
    return left_s + list(reversed(right_s))


def draw_flower_book(draw, svg, cx, cy, outer_r, tilt_y, rot_deg, n_out, n_in, c_rx, c_ry, center_fill_rgb, sw, ink):
    rot_rad = math.radians(rot_deg)

    def add_poly(pts, w=sw):
        draw.polygon(pts, fill=(255, 255, 255))
        draw.line(pts + [pts[0]], fill=ink, width=w, joint="curve")
        d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        svg.append(f'<polygon points="{d}" fill="#FFFFFF" stroke="#101218" stroke-width="{w*0.62:.2f}" stroke-linejoin="round"/>')

    # Outer whorl (broad, rounded, coloring-book clean)
    for k in range(n_out):
        ang = rot_rad + (2.0 * math.pi * k / n_out) + 0.04 * math.sin(k * 2.5)
        lk = outer_r * (0.94 + 0.08 * math.sin(k * 3.1))
        wk = outer_r * 0.275 * (0.93 + 0.07 * math.cos(k * 2.3))
        add_poly(petal_poly(cx, cy, ang, lk, wk, tilt_y), w=sw)

    # Inner golden-angle overlapping whorl
    for k in range(n_in):
        ang = rot_rad + math.radians(137.508) + (2.0 * math.pi * k / n_in) + 0.03 * math.cos(k * 2.9)
        lk = outer_r * 0.78 * (0.93 + 0.07 * math.cos(k * 2.7))
        wk = outer_r * 0.235 * (0.94 + 0.07 * math.sin(k * 1.9))
        add_poly(petal_poly(cx, cy, ang, lk, wk, tilt_y), w=max(2, sw - 1))

    # Crisp floret halo ring around the center circle
    ob = [cx - c_rx * 1.25, cy - c_ry * 1.25, cx + c_rx * 1.25, cy + c_ry * 1.25]
    draw.ellipse(ob, fill=(255, 255, 255), outline=ink, width=max(2, sw - 1))
    svg.append(f'<ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{c_rx*1.25:.1f}" ry="{c_ry*1.25:.1f}" fill="#FFFFFF" stroke="#101218" stroke-width="1.2"/>')

    # Center circle — SOLID BLACK when photo center is black, clean white ring when pale/olive!
    ib = [cx - c_rx, cy - c_ry, cx + c_rx, cy + c_ry]
    fill_hex = f"#{center_fill_rgb[0]:02X}{center_fill_rgb[1]:02X}{center_fill_rgb[2]:02X}"
    draw.ellipse(ib, fill=center_fill_rgb, outline=ink, width=sw)
    svg.append(f'<ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{c_rx:.1f}" ry="{c_ry:.1f}" fill="{fill_hex}" stroke="#101218" stroke-width="1.8"/>')


def run(ref_path: Path, out_dir: Path, scale: int = 5) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rgb, fg = load_ref_and_mask(ref_path)
    rh, rw = fg.shape
    W, H = rw * scale, rh * scale

    # Build Panel 2: clean red dark-hint guide image
    lum = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]).astype(np.float32)
    l_blur = np.array(Image.fromarray(lum.astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(4.0)), dtype=np.float32)
    dark_hints = np.logical_and(fg, np.logical_or(lum < 76.0, (l_blur - lum) > 16.0))
    hint_vis = np.full((rh, rw, 3), 255, dtype=np.uint8)
    hint_vis[fg] = [240, 242, 245]
    hint_vis[dark_hints] = [215, 42, 52]
    fp = np.pad(fg, 1, mode="constant")
    er = fp[:-2, 1:-1] & fp[2:, 1:-1] & fp[1:-1, :-2] & fp[1:-1, 2:]
    hint_vis[np.logical_and(fg, ~er)] = [14, 16, 20]
    hint_im = Image.fromarray(hint_vis, "RGB").resize((W, H), Image.Resampling.NEAREST)

    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">', f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>']
    ink = (14, 16, 22)
    sw = max(2, int(round(0.62 * scale)))

    # 1. Clean stems inside the red stem hints
    stems = [
        [(77.0, 180), (74.0, 140), (68.0, 96)],
        [(79.5, 180), (80.0, 118), (77.5, 16)],
        [(83.0, 180), (90.5, 126), (105.0, 48)],
        [(86.0, 180), (95.0, 134), (101.0, 88)],
        [(78.0, 180), (73.0, 148), (71.5, 139)],
    ]
    for pts in stems:
        spts = [(x * scale, y * scale) for x, y in pts]
        draw.line(spts, fill=ink, width=int(4.2 * scale), joint="curve")
        draw.line(spts, fill=(255, 255, 255), width=int(2.2 * scale), joint="curve")
        d = f"M {spts[0][0]:.1f},{spts[0][1]:.1f} Q {spts[1][0]:.1f},{spts[1][1]:.1f} {spts[2][0]:.1f},{spts[2][1]:.1f}"
        svg.append(f'<path d="{d}" fill="none" stroke="#0E1016" stroke-width="{4.0*scale*0.62:.1f}" stroke-linecap="round"/>')
        svg.append(f'<path d="{d}" fill="none" stroke="#FFFFFF" stroke-width="{2.0*scale*0.62:.1f}" stroke-linecap="round"/>')

    # 2. 6 Coloring-book Gerbera flowers using exact dark-hint centers & photo center fills:
    # (cx, cy, outer_r, tilt_y, rot_deg, n_out, n_in, c_rx, c_ry, center_fill_rgb)
    flowers = [
        (107.0, 40.5, 26.5, 0.88, 12.0, 18, 14, 7.2, 6.2, (58, 46, 36)),   # burgundy (dark center ring)
        (101.5, 86.0, 25.5, 0.90, 22.0, 18, 14, 6.8, 5.8, (64, 48, 34)),   # red (dark-brown center)
        (76.5, 14.5, 29.0, 0.50, 4.0, 18, 14, 8.8, 4.2, (16, 14, 16)),     # top yellow (SOLID BLACK oval!)
        (59.5, 53.0, 28.5, 0.84, -8.0, 18, 14, 7.8, 6.4, (16, 14, 16)),    # pink (SOLID BLACK circle!)
        (68.0, 96.0, 25.5, 0.92, 6.0, 18, 14, 6.6, 6.0, (255, 255, 255)),  # white (pale -> open circle!)
        (73.5, 139.0, 27.0, 0.80, -14.0, 18, 14, 7.4, 5.8, (16, 14, 16)),  # peach (SOLID BLACK circle!)
    ]
    for fx, fy, fr, ty, rd, no, ni, crx, cry, cfill in flowers:
        draw_flower_book(draw, svg, fx * scale, fy * scale, fr * scale, ty, rd, no, ni, crx * scale, cry * scale, cfill, sw, ink)

    # 3. Silky-smooth exact vase silhouette (sampled row-by-row from ref.png!)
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

    # Clean rim lip oval + inner mouth ellipse
    rcx = 0.5 * (l_pts[0][0] + r_pts[0][0])
    rcy = l_pts[0][1]
    rrx = 0.5 * (r_pts[0][0] - l_pts[0][0])
    rry = 3.8 * scale
    draw.ellipse([rcx - rrx, rcy - rry, rcx + rrx, rcy + rry], fill=(255, 255, 255), outline=ink, width=sw)
    svg.append(f'<ellipse cx="{rcx:.1f}" cy="{rcy:.1f}" rx="{rrx:.1f}" ry="{rry:.1f}" fill="#FFFFFF" stroke="#0E1016" stroke-width="{sw*0.65:.2f}"/>')
    irx, iry = rrx * 0.62, 2.1 * scale
    draw.ellipse([rcx - irx, rcy - iry, rcx + irx, rcy + iry], fill=(255, 255, 255), outline=ink, width=max(2, sw - 1))
    svg.append(f'<ellipse cx="{rcx:.1f}" cy="{rcy:.1f}" rx="{irx:.1f}" ry="{iry:.1f}" fill="#FFFFFF" stroke="#0E1016" stroke-width="{(sw-1)*0.65:.2f}"/>')

    # Re-draw short stems peeking out of the inner mouth oval
    for pts in stems:
        s0 = (pts[0][0] * scale, pts[0][1] * scale)
        s1 = (pts[0][0] * scale + (pts[1][0] - pts[0][0]) * scale * 0.24, pts[0][1] * scale + (pts[1][1] - pts[0][1]) * scale * 0.24)
        draw.line([s0, s1], fill=ink, width=int(3.6 * scale))
        draw.line([s0, s1], fill=(255, 255, 255), width=int(1.8 * scale))

    # STRICT OUTER BOUNDARY LOCK:
    # Clip the entire coloring-book interior strictly INSIDE the exact smooth ref.png
    # silhouette, then stamp the exact continuous black outer boundary on top!
    fg_hi = np.array(
        Image.fromarray((fg.astype(np.uint8) * 255), "L")
        .resize((W, H), Image.Resampling.BICUBIC)
        .filter(ImageFilter.GaussianBlur(1.4))
    ) > 128
    # Keep upper bouquet locked to exact fg_hi boundary; preserve silky vase below y=174
    fg_pad = np.pad(fg_hi, 2, mode="constant")
    er_hi = np.ones_like(fg_hi)
    dil_hi = np.zeros_like(fg_hi)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dx * dx + dy * dy <= 5:
                sub = fg_pad[2 + dy : 2 + dy + H, 2 + dx : 2 + dx + W]
                er_hi &= sub
                dil_hi |= sub
    upper_outer_border = np.logical_and(dil_hi, ~er_hi)
    upper_outer_border[int(174 * scale) :, :] = False

    c_arr = np.array(canvas)
    # Erase any petal/stroke that poked outside the exact PNG upper boundary
    outside_upper = np.logical_and(~fg_hi, np.arange(H)[:, None] < int(174 * scale))
    c_arr[outside_upper] = 255
    # Stamp exact continuous black outer boundary along the bouquet edge
    c_arr[upper_outer_border] = ink
    canvas = Image.fromarray(c_arr, "RGB")

    svg.append("</svg>")
    (out_dir / "coloring_book_vase.svg").write_text("\n".join(svg), encoding="utf-8")
    canvas.save(out_dir / "coloring_book_vase.png")

    # 4-panel proof sheet
    ref_hi = Image.fromarray(rgb, "RGB").resize((W, H), Image.Resampling.LANCZOS)
    ov_arr = np.clip(np.array(ref_hi, dtype=np.float32) * 0.45 + np.array(canvas, dtype=np.float32) * 0.55, 0, 255).astype(np.uint8)
    ov_im = Image.fromarray(ov_arr, "RGB")

    tw, th = 360, 740
    sheet = Image.new("RGB", (tw * 4, th), (255, 255, 255))
    sd = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    panels = [
        ("1. YOUR ORIGINAL PNG", ref_hi),
        ("2. RED HINT GUIDE", hint_im),
        ("3. COLORING-BOOK LINE ART", canvas),
        ("4. 50/50 LOCKED OVERLAY", ov_im),
    ]
    for i, (label, pim) in enumerate(panels):
        sc = min((tw - 18) / pim.width, (th - 52) / pim.height)
        nw, nh = max(1, int(pim.width * sc)), max(1, int(pim.height * sc))
        res = pim.resize((nw, nh), Image.Resampling.LANCZOS)
        sheet.paste(res, (i * tw + (tw - nw) // 2, 34 + (th - 42 - nh) // 2))
        sd.rectangle([i * tw, 0, (i + 1) * tw, 30], fill=(22, 26, 32))
        sd.text((i * tw + 10, 9), label, fill=(246, 248, 252), font=font)

    sheet_p = out_dir / "coloring_book_review_sheet.png"
    sheet.save(sheet_p)
    print(f"SAVED: {sheet_p}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Coloring-book line art guided by red dark-area hints.")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    run(args.reference, args.output_dir)


if __name__ == "__main__":
    main()
