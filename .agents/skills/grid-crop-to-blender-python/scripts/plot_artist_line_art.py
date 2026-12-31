#!/usr/bin/env python3
"""Artist / pen-plotter clean coloring-book line drawing generator (`plot_artist_line_art.py`).

Instead of stamping an edge-detection filter on a PNG, this draws crisp, smooth,
closed vector pen strokes (like a real artist sketching with a fine pencil / plotter)
in exact back-to-front painter's occlusion order — ready for coloring or 3D deduction:
  - Vase: smooth rolled lip, inner oval mouth opening, neck, shoulder, body, flat base
  - Stems: clean parallel curved tubes emerging from the hollow mouth
  - 6 Gerbera flowers: individually drawn broad, soft-rounded overlapping petals +
    tilted elliptical center discs + inner floret ring

Outputs both crisp high-res PNG and scalable SVG!
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def vase_outer_profile_points(cx: float, y_top: float, y_bot: float, scale_x: float) -> list[tuple[float, float]]:
    """Return smooth symmetric vase half-profile (t_from_top, half_width_px) fitted to ref.png."""
    # Exact proportions measured from ref.png (142 x 372)
    knots = [
        (0.00, 0.255),  # rim top outer edge
        (0.025, 0.278), # flared lip roll
        (0.055, 0.232), # lip underside
        (0.095, 0.188), # narrow neck indent
        (0.145, 0.205), # neck flare into shoulder
        (0.220, 0.302), # rounded upper shoulder
        (0.320, 0.365), # widest shoulder bulge
        (0.460, 0.360), # upper body
        (0.640, 0.328), # mid body gentle taper
        (0.820, 0.285), # lower body taper
        (0.955, 0.240), # foot curve
        (1.000, 0.195), # flat bottom edge
    ]
    h = y_bot - y_top
    pts = []
    # Smooth Catmull-Rom interpolation
    ext = [knots[0]] + knots + [knots[-1]]
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        for s in range(8):
            u = s / 8.0
            u2, u3 = u * u, u * u * u
            t = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * u + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * u2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * u3)
            r = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * u + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * u2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * u3)
            pts.append((y_top + t * h, r * scale_x))
    pts.append((y_bot, knots[-1][1] * scale_x))
    return pts


def draw_petal_polygon(
    cx: float,
    cy: float,
    angle: float,
    length: float,
    width: float,
    tilt_y: float,
    round_tip: float = 0.94,
    steps: int = 12,
) -> list[tuple[float, float]]:
    """Generate a smooth closed obovate rounded Gerbera petal contour."""
    ca, sa = math.cos(angle), math.sin(angle)
    left_side = []
    right_side = []
    for i in range(steps + 1):
        u = i / float(steps)  # 0=base, 1=tip
        if u <= 0.68:
            t = u / 0.68
            wf = 0.34 + 0.66 * (1.0 - (1.0 - t) ** 1.65)
        else:
            t = (u - 0.68) / 0.32
            wf = max(0.0, math.sqrt(max(0.0, 1.0 - t * t))) * round_tip
        hw = width * 0.5 * wf
        local_x = u * length
        # Left and right local points
        lx, ly = local_x, -hw
        rx, ry = local_x, hw
        # Rotate in flower plane, then apply oblique perspective foreshortening (tilt_y)
        px_l = cx + (lx * ca - ly * sa)
        py_l = cy + (lx * sa + ly * ca) * tilt_y
        px_r = cx + (rx * ca - ry * sa)
        py_r = cy + (rx * sa + ry * ca) * tilt_y
        left_side.append((px_l, py_l))
        right_side.append((px_r, py_r))
    return left_side + list(reversed(right_side))


def draw_gerbera_plotter(
    draw: ImageDraw.ImageDraw,
    svg_lines: list[str],
    cx: float,
    cy: float,
    outer_r: float,
    tilt_y: float,
    rot_deg: float,
    n_outer: int,
    n_inner: int,
    center_rx: float,
    center_ry: float,
    stroke_w: int = 3,
    ink=(18, 20, 26),
):
    """Draw a complete layered Gerbera flower with white occlusion fill & crisp pen lines."""
    rot_rad = math.radians(rot_deg)

    def add_poly(pts, width=stroke_w, fill=(255, 255, 255), stroke=ink):
        draw.polygon(pts, fill=fill)
        draw.line(pts + [pts[0]], fill=stroke, width=width, joint="curve")
        d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        svg_lines.append(
            f'<polygon points="{d}" fill="#FFFFFF" stroke="#12141A" stroke-width="{width * 0.65:.2f}" stroke-linejoin="round" stroke-linecap="round"/>'
        )

    # Outer whorl (longer, slightly broader rounded petals)
    for k in range(n_outer):
        ang = rot_rad + (2.0 * math.pi * k / n_outer) + 0.04 * math.sin(k * 2.7)
        len_k = outer_r * (0.94 + 0.08 * math.sin(k * 3.1))
        wid_k = outer_r * 0.255 * (0.93 + 0.09 * math.cos(k * 2.3))
        pts = draw_petal_polygon(cx, cy, ang, len_k, wid_k, tilt_y=tilt_y)
        add_poly(pts, width=stroke_w)

    # Inner overlapping whorl (slightly shorter, interleaved at golden-angle offset)
    for k in range(n_inner):
        ang = rot_rad + math.radians(137.508) + (2.0 * math.pi * k / n_inner) + 0.03 * math.cos(k * 3.3)
        len_k = outer_r * 0.78 * (0.93 + 0.09 * math.cos(k * 2.9))
        wid_k = outer_r * 0.225 * (0.94 + 0.08 * math.sin(k * 1.9))
        pts = draw_petal_polygon(cx, cy, ang, len_k, wid_k, tilt_y=tilt_y)
        add_poly(pts, width=max(2, stroke_w - 1))

    # Optional subtle center crease line on visible outer petals
    for k in range(n_inner):
        ang = rot_rad + math.radians(137.508) + (2.0 * math.pi * k / n_inner) + 0.03 * math.cos(k * 3.3)
        x0 = cx + math.cos(ang) * (center_rx * 1.05)
        y0 = cy + math.sin(ang) * (center_rx * 1.05) * tilt_y
        x1 = cx + math.cos(ang) * (outer_r * 0.56)
        y1 = cy + math.sin(ang) * (outer_r * 0.56) * tilt_y
        draw.line([(x0, y0), (x1, y1)], fill=(110, 114, 122), width=max(1, stroke_w - 2))
        svg_lines.append(
            f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="#7A7E86" stroke-width="0.9" stroke-linecap="round"/>'
        )

    # Outer floret ring + tilted elliptical center disc
    outer_box = [cx - center_rx * 1.24, cy - center_ry * 1.24, cx + center_rx * 1.24, cy + center_ry * 1.24]
    draw.ellipse(outer_box, fill=(255, 255, 255), outline=ink, width=max(2, stroke_w - 1))
    svg_lines.append(
        f'<ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{center_rx*1.24:.1f}" ry="{center_ry*1.24:.1f}" fill="#FFFFFF" stroke="#12141A" stroke-width="1.3"/>'
    )

    inner_box = [cx - center_rx, cy - center_ry, cx + center_rx, cy + center_ry]
    draw.ellipse(inner_box, fill=(255, 255, 255), outline=ink, width=stroke_w)
    svg_lines.append(
        f'<ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{center_rx:.1f}" ry="{center_ry:.1f}" fill="#FFFFFF" stroke="#12141A" stroke-width="1.8"/>'
    )


def build_artist_line_art(ref_path: Path, out_dir: Path, scale: int = 5) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ref = Image.open(ref_path).convert("RGBA")
    rw, rh = ref.size  # 142 x 372
    W, H = rw * scale, rh * scale

    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>',
    ]

    ink = (18, 20, 26)
    sw = max(2, int(round(0.62 * scale)))

    # 1. Curved stems (drawn first, tucked cleanly behind flowers & inside vase mouth)
    vase_cx = 80.5 * scale
    vase_top = 176.0 * scale
    vase_bot = 368.0 * scale
    vase_sx = 108.0 * scale

    stem_paths = [
        [(76.5, 180), (74.5, 138), (68.0, 96)],
        [(79.0, 180), (80.5, 118), (80.0, 26)],
        [(82.5, 180), (89.0, 128), (104.0, 56)],
        [(85.0, 180), (93.0, 134), (101.0, 92)],
        [(78.0, 180), (72.0, 146), (69.0, 138)],
    ]
    for pts in stem_paths:
        spts = [(x * scale, y * scale) for x, y in pts]
        # Draw double-line hollow pen stem (white fill inside black borders!)
        draw.line(spts, fill=ink, width=int(4.2 * scale), joint="curve")
        draw.line(spts, fill=(255, 255, 255), width=int(2.2 * scale), joint="curve")
        d = f"M {spts[0][0]:.1f},{spts[0][1]:.1f} Q {spts[1][0]:.1f},{spts[1][1]:.1f} {spts[2][0]:.1f},{spts[2][1]:.1f}"
        svg_lines.append(f'<path d="{d}" fill="none" stroke="#12141A" stroke-width="{4.0*scale*0.65:.1f}" stroke-linecap="round"/>')
        svg_lines.append(f'<path d="{d}" fill="none" stroke="#FFFFFF" stroke-width="{2.1*scale*0.65:.1f}" stroke-linecap="round"/>')

    # 2. All 6 Gerbera flowers in exact back-to-front painter's occlusion order:
    # (cx, cy, outer_r, tilt_y, rot_deg, n_outer, n_inner, c_rx, c_ry)
    flowers = [
        (106.5, 43.0, 26.5, 0.88, 12.0, 18, 14, 7.0, 6.2),   # upper-right burgundy (back)
        (98.5, 88.0, 26.0, 0.90, 22.0, 18, 14, 6.8, 6.0),    # mid-right red
        (76.5, 17.5, 29.0, 0.50, 4.0, 18, 14, 8.8, 4.2),     # top yellow (oblique tilted oval!)
        (57.0, 52.0, 28.5, 0.84, -8.0, 18, 14, 7.6, 6.2),    # upper-left pink
        (68.0, 96.0, 26.0, 0.92, 6.0, 18, 14, 6.8, 6.2),     # mid-left cream/white
        (68.5, 139.0, 27.5, 0.80, -14.0, 18, 14, 7.4, 5.8),  # bottom peach (front)
    ]
    for fx, fy, fr, ty, rd, no, ni, crx, cry in flowers:
        draw_gerbera_plotter(
            draw,
            svg_lines,
            cx=fx * scale,
            cy=fy * scale,
            outer_r=fr * scale,
            tilt_y=ty,
            rot_deg=rd,
            n_outer=no,
            n_inner=ni,
            center_rx=crx * scale,
            center_ry=cry * scale,
            stroke_w=sw,
            ink=ink,
        )

    # 3. Ceramic vase (drawn cleanly over bottom of stems!)
    prof = vase_outer_profile_points(vase_cx, vase_top, vase_bot, vase_sx)
    left_pts = [(vase_cx - hw, y) for y, hw in prof]
    right_pts = [(vase_cx + hw, y) for y, hw in prof]
    vase_poly = left_pts + list(reversed(right_pts))
    draw.polygon(vase_poly, fill=(255, 255, 255))
    draw.line(vase_poly + [vase_poly[0]], fill=ink, width=sw + 1, joint="curve")
    vd = " ".join(f"{x:.1f},{y:.1f}" for x, y in vase_poly)
    svg_lines.append(
        f'<polygon points="{vd}" fill="#FFFFFF" stroke="#12141A" stroke-width="{(sw+1)*0.68:.2f}" stroke-linejoin="round"/>'
    )

    # Flared rim lip inner oval opening + subtle horizontal lip crease
    rim_rx = 0.255 * vase_sx
    rim_ry = 4.8 * scale
    rim_box = [vase_cx - rim_rx, vase_top - rim_ry, vase_cx + rim_rx, vase_top + rim_ry]
    draw.ellipse(rim_box, fill=(255, 255, 255), outline=ink, width=sw)
    svg_lines.append(
        f'<ellipse cx="{vase_cx:.1f}" cy="{vase_top:.1f}" rx="{rim_rx:.1f}" ry="{rim_ry:.1f}" fill="#FFFFFF" stroke="#12141A" stroke-width="{sw*0.65:.2f}"/>'
    )
    in_rx = 0.165 * vase_sx
    in_ry = 2.8 * scale
    in_box = [vase_cx - in_rx, vase_top - in_ry, vase_cx + in_rx, vase_top + in_ry]
    draw.ellipse(in_box, fill=(255, 255, 255), outline=ink, width=max(2, sw - 1))
    svg_lines.append(
        f'<ellipse cx="{vase_cx:.1f}" cy="{vase_top:.1f}" rx="{in_rx:.1f}" ry="{in_ry:.1f}" fill="#FFFFFF" stroke="#12141A" stroke-width="{(sw-1)*0.65:.2f}"/>'
    )

    # Re-draw short visible stem segments peeking right out of the inner mouth oval
    for pts in stem_paths:
        s0 = (pts[0][0] * scale, pts[0][1] * scale)
        s1 = (pts[0][0] * scale + (pts[1][0] - pts[0][0]) * scale * 0.28, pts[0][1] * scale + (pts[1][1] - pts[0][1]) * scale * 0.28)
        draw.line([s0, s1], fill=ink, width=int(3.6 * scale))
        draw.line([s0, s1], fill=(255, 255, 255), width=int(1.8 * scale))

    # Gentle artist contour shading arcs on the vase shoulder & side (minimalist pen curves!)
    sh_l = [(vase_cx - 0.27 * vase_sx, vase_top + 48 * scale), (vase_cx - 0.29 * vase_sx, vase_top + 95 * scale), (vase_cx - 0.24 * vase_sx, vase_top + 165 * scale)]
    draw.line(sh_l, fill=(140, 144, 152), width=max(1, sw - 2), joint="curve")
    svg_lines.append(
        f'<path d="M {sh_l[0][0]:.1f},{sh_l[0][1]:.1f} Q {sh_l[1][0]:.1f},{sh_l[1][1]:.1f} {sh_l[2][0]:.1f},{sh_l[2][1]:.1f}" fill="none" stroke="#8C9098" stroke-width="1.2" stroke-linecap="round"/>'
    )

    svg_lines.append("</svg>")
    svg_p = out_dir / "artist_flower_vase.svg"
    svg_p.write_text("\n".join(svg_lines), encoding="utf-8")

    png_p = out_dir / "artist_line_art.png"
    canvas.save(png_p)

    # 3-Panel Review Sheet: Original | Artist Pen-Plotter Drawing | 50/50 Alignment Overlay
    ref_hi = ref.convert("RGBA").resize((W, H), Image.Resampling.LANCZOS)
    ref_white = Image.new("RGB", (W, H), (255, 255, 255))
    ref_white.paste(ref_hi, mask=ref_hi.split()[3])

    ov_arr = np.clip(np.array(ref_white, dtype=np.float32) * 0.50 + np.array(canvas, dtype=np.float32) * 0.50, 0, 255).astype(np.uint8)
    ov_im = Image.fromarray(ov_arr, "RGB")

    tw, th = 420, 820
    sheet = Image.new("RGB", (tw * 3, th), (255, 255, 255))
    sdraw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    panels = [
        ("1. YOUR REFERENCE PNG", ref_white),
        ("2. ARTIST PEN-PLOTTER LINE ART", canvas),
        ("3. ALIGNMENT OVERLAY (50/50)", ov_im),
    ]
    for i, (label, pim) in enumerate(panels):
        sc = min((tw - 20) / pim.width, (th - 56) / pim.height)
        nw, nh = max(1, int(pim.width * sc)), max(1, int(pim.height * sc))
        res = pim.resize((nw, nh), Image.Resampling.LANCZOS)
        sheet.paste(res, (i * tw + (tw - nw) // 2, 36 + (th - 46 - nh) // 2))
        sdraw.rectangle([i * tw, 0, (i + 1) * tw, 30], fill=(22, 26, 32))
        sdraw.text((i * tw + 12, 9), label, fill=(246, 248, 252), font=font)

    sheet_p = out_dir / "artist_review_sheet.png"
    sheet.save(sheet_p)
    print(f"ARTIST LINE ART SAVED: {png_p} | {svg_p} | {sheet_p}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate artist-drawn coloring-book SVG/PNG line art.")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    build_artist_line_art(args.reference, args.output_dir)


if __name__ == "__main__":
    main()
