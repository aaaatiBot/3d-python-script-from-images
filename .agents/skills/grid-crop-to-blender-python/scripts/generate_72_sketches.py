#!/usr/bin/env python3
"""Step 2 — Generate 72 pure-Python pen-plotter sketches at 5° intervals (0°..355°).

Takes the exact approved Step 1 flower-vase silhouette and rotates it across all
72 angles around the vertical Y axis in true 3D:
  - Exact rotational vase silhouette with rim & inner mouth oval (consistent across 360°)
  - All 6 unique flowers placed in 3D (x, y, z) with proper Z-depth painter's sorting
  - Foreshortened petals + center discs when turning away, plus clean calyx domes on flower backs
  - Hollow stems always connecting from the vase mouth to each flower's rotating back

Outputs:
  - frames/sketch_000.png .. sketch_355.png (all 72 sketches)
  - all_72_sketches_sheet.png (9x8 contact sheet of all 72)
  - key_8_angles_sheet.png (0, 45, 90, 135, 180, 225, 270, 315 deg)
  - flower_vase_360_sketch.gif (smooth 360° turnaround animation)
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_ref_mask(ref_path: Path, bg_tol: int = 20) -> np.ndarray:
    arr = np.array(Image.open(ref_path).convert("RGBA"))
    alpha = arr[:, :, 3]
    if np.mean(alpha < 245) > 0.05:
        return alpha > 128
    rgb_i = arr[:, :, :3].astype(np.int16)
    border = np.concatenate([rgb_i[0], rgb_i[-1], rgb_i[:, 0], rgb_i[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    return np.linalg.norm(rgb_i - bg, axis=2) > bg_tol


def gauss_smooth_1d(vals: list[float], sigma: float = 2.6) -> list[float]:
    a = np.array(vals, dtype=np.float32)
    rad = max(1, int(round(sigma * 3)))
    kx = np.arange(-rad, rad + 1, dtype=np.float32)
    k = np.exp(-0.5 * (kx / sigma) ** 2)
    k /= k.sum()
    padded = np.pad(a, rad, mode="edge")
    return [float(np.dot(padded[i : i + len(k)], k)) for i in range(len(a))]


def extract_vase_half_profile(fg: np.ndarray, y_top_px: int = 174) -> tuple[float, list[tuple[float, float]]]:
    rh, _ = fg.shape
    ys, ls, rs = [], [], []
    for y in range(y_top_px, rh):
        xs = np.where(fg[y])[0]
        if len(xs) >= 4:
            ys.append(float(y))
            ls.append(float(xs[0]))
            rs.append(float(xs[-1] + 1))
    sl = gauss_smooth_1d(ls, sigma=2.6)
    sr = gauss_smooth_1d(rs, sigma=2.6)
    cxs = [0.5 * (l + r) for l, r in zip(sl, sr)]
    vase_cx = float(np.median(cxs))
    profile = [(y, 0.5 * (r - l)) for y, l, r in zip(ys, sl, sr)]
    return vase_cx, profile


def draw_rotated_flower(
    draw: ImageDraw.ImageDraw,
    sx: float,
    sy: float,
    outer_r: float,
    c_rx: float,
    c_ry: float,
    tilt_y: float,
    facing_cos: float,
    facing_sin: float,
    center_fill_rgb: tuple[int, int, int],
    scale: int,
    sw: int,
    ink=(14, 16, 22),
    seed: int = 0,
) -> None:
    """Draw a flower head projected at any horizontal view angle around 360°."""
    # Effective horizontal foreshortening based on angle to camera
    h_squash = max(0.24, abs(facing_cos))
    is_back = facing_cos < -0.08
    # Flip curve slightly when viewed past edge-on
    flip = -1.0 if facing_sin < 0 else 1.0

    def petal_pts(ang: float, length: float, width: float, bend: float):
        ca, sa = math.cos(ang), math.sin(ang)
        left_s, right_s = [], []
        r0 = max(c_rx * 0.85, c_ry * 0.85)
        for s in range(9):
            u = s / 8.0
            if u <= 0.72:
                t = u / 0.72
                wf = 0.28 + 0.72 * (1.0 - (1.0 - t) ** 1.55)
            else:
                t = (u - 0.72) / 0.28
                wf = max(0.0, math.sqrt(max(0.0, 1.0 - t * t))) * 0.96
            hw = width * 0.5 * wf
            ru = r0 + (length - r0) * u
            sway = bend * math.sin(u * math.pi) * u
            lx, ly = ru, sway - hw
            rx, ry = ru, sway + hw
            # Apply oblique pitch (tilt_y) AND horizontal yaw foreshortening (h_squash)
            dx_l = (lx * ca - ly * sa) * h_squash
            dy_l = (lx * sa + ly * ca) * tilt_y
            dx_r = (rx * ca - ry * sa) * h_squash
            dy_r = (rx * sa + ry * ca) * tilt_y
            left_s.append(((sx + dx_l) * scale, (sy + dy_l) * scale))
            right_s.append(((sx + dx_r) * scale, (sy + dy_r) * scale))
        return left_s + list(reversed(right_s))

    # Back whorl (18 petals)
    for k in range(18):
        ang = (2.0 * math.pi * k / 18.0) + 0.04 * math.sin(k * 2.5 + seed)
        ln = outer_r * (0.94 + 0.07 * math.cos(k * 3.1 + seed))
        wd = outer_r * 0.265
        pts = petal_pts(ang, ln, wd, 0.7 * flip * math.sin(k * 1.9 + seed))
        draw.polygon(pts, fill=(255, 255, 255))
        draw.line(pts + [pts[0]], fill=ink, width=max(1, sw - 1), joint="curve")

    # Front whorl (16 golden-angle petals)
    for k in range(16):
        ang = math.radians(137.508) + (2.0 * math.pi * k / 16.0) + 0.03 * math.cos(k * 3.0 + seed)
        ln = outer_r * 0.80 * (0.94 + 0.07 * math.sin(k * 2.9 + seed))
        wd = outer_r * 0.235
        pts = petal_pts(ang, ln, wd, -0.55 * flip * math.cos(k * 2.2 + seed))
        draw.polygon(pts, fill=(255, 255, 255))
        draw.line(pts + [pts[0]], fill=ink, width=sw, joint="curve")

    # Front shows oval center disc; BACK shows clean botanical green-outline calyx receptacle dome!
    eff_rx = max(2.0, c_rx * h_squash)
    if is_back:
        calyx_box = [
            (sx - eff_rx * 1.35) * scale,
            (sy - c_ry * 1.25) * scale,
            (sx + eff_rx * 1.35) * scale,
            (sy + c_ry * 1.25) * scale,
        ]
        draw.ellipse(calyx_box, fill=(242, 246, 238), outline=ink, width=sw)
        # Small sepal ticks radiating on the back calyx
        for k in range(8):
            a = 2.0 * math.pi * k / 8.0
            tx0 = (sx + math.cos(a) * eff_rx * 0.45) * scale
            ty0 = (sy + math.sin(a) * c_ry * 0.45) * scale
            tx1 = (sx + math.cos(a) * eff_rx * 1.25) * scale
            ty1 = (sy + math.sin(a) * c_ry * 1.15) * scale
            draw.line([(tx0, ty0), (tx1, ty1)], fill=(65, 72, 68), width=max(1, sw - 2))
    else:
        ob = [
            (sx - eff_rx * 1.22) * scale,
            (sy - c_ry * 1.22) * scale,
            (sx + eff_rx * 1.22) * scale,
            (sy + c_ry * 1.22) * scale,
        ]
        draw.ellipse(ob, fill=(255, 255, 255), outline=ink, width=max(1, sw - 1))
        ib = [
            (sx - eff_rx) * scale,
            (sy - c_ry) * scale,
            (sx + eff_rx) * scale,
            (sy + c_ry) * scale,
        ]
        draw.ellipse(ib, fill=center_fill_rgb, outline=ink, width=sw)


def render_sketch_at_angle(
    theta_deg: float,
    vase_cx: float,
    vase_profile: list[tuple[float, float]],
    flowers_3d: list[dict],
    rw: int,
    rh: int,
    scale: int = 2,
) -> Image.Image:
    W, H = rw * scale, rh * scale
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    ink = (14, 16, 22)
    sw = max(1, int(round(0.65 * scale)))
    rad = math.radians(theta_deg)
    ct, st = math.cos(rad), math.sin(rad)

    # Rotate every 3D flower & sort back-to-front by rotated depth z_rot
    items = []
    for idx, f in enumerate(flowers_3d):
        dx = f["x"] - vase_cx
        dz = f["z"]  # depth axis (+z = away from camera at 0°)
        rx = dx * ct + dz * st
        rz = -dx * st + dz * ct
        sx = vase_cx + rx
        sy = f["y"]
        # Flower's own horizontal normal rotated with object
        nx0, nz0 = math.sin(math.radians(f["yaw0_deg"])), -math.cos(math.radians(f["yaw0_deg"]))
        nz = -nx0 * st + nz0 * ct
        nx = nx0 * ct + nz0 * st
        items.append((rz, idx, f, sx, sy, -nz, nx))

    # Draw stems behind/between flowers (sorted back-to-front by flower depth)
    items_sorted = sorted(items, key=lambda t: t[0], reverse=True)
    mouth_y = vase_profile[0][0]
    mouth_rx = vase_profile[0][1]

    for rz, idx, f, sx, sy, facing_cos, facing_sin in items_sorted:
        base_x = vase_cx + (sx - vase_cx) * 0.22
        mid_x = 0.5 * (base_x + sx)
        mid_y = 0.5 * (mouth_y + sy)
        spts = [(base_x * scale, (mouth_y + 4) * scale), (mid_x * scale, mid_y * scale), (sx * scale, sy * scale)]
        draw.line(spts, fill=ink, width=max(2, int(3.0 * scale)), joint="curve")
        draw.line(spts, fill=(255, 255, 255), width=max(1, int(1.4 * scale)), joint="curve")

        draw_rotated_flower(
            draw=draw,
            sx=sx,
            sy=sy,
            outer_r=f["outer_r"],
            c_rx=f["c_rx"],
            c_ry=f["c_ry"],
            tilt_y=f["tilt_y"],
            facing_cos=facing_cos,
            facing_sin=facing_sin,
            center_fill_rgb=f["center_fill"],
            scale=scale,
            sw=sw,
            ink=ink,
            seed=idx * 17,
        )

    # Silky-smooth rotationally symmetric vase silhouette (identical width at ALL 72 angles!)
    l_pts = [((vase_cx - hw) * scale, y * scale) for y, hw in vase_profile]
    r_pts = [((vase_cx + hw) * scale, y * scale) for y, hw in vase_profile]
    vase_poly = l_pts + list(reversed(r_pts))
    draw.polygon(vase_poly, fill=(255, 255, 255))
    draw.line(vase_poly + [vase_poly[0]], fill=ink, width=sw + 1, joint="curve")

    # Flared rim lip + inner mouth oval
    rcx = vase_cx * scale
    rcy = mouth_y * scale
    rrx = mouth_rx * scale
    rry = 3.8 * scale
    draw.ellipse([rcx - rrx, rcy - rry, rcx + rrx, rcy + rry], fill=(255, 255, 255), outline=ink, width=sw)
    irx, iry = rrx * 0.62, 2.0 * scale
    draw.ellipse([rcx - irx, rcy - iry, rcx + irx, rcy + iry], fill=(255, 255, 255), outline=ink, width=max(1, sw - 1))

    # Re-draw short stems peeking out of the inner mouth oval
    for rz, idx, f, sx, sy, _, _ in items_sorted:
        base_x = vase_cx + (sx - vase_cx) * 0.22
        top_x = base_x + (sx - base_x) * 0.08
        top_y = mouth_y - 3.5
        draw.line([(base_x * scale, (mouth_y + 1.0) * scale), (top_x * scale, top_y * scale)], fill=ink, width=max(2, int(2.6 * scale)))
        draw.line([(base_x * scale, (mouth_y + 1.0) * scale), (top_x * scale, top_y * scale)], fill=(255, 255, 255), width=max(1, int(1.2 * scale)))

    return canvas


def run(ref_path: Path, out_dir: Path, step_deg: int = 5) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    fg = load_ref_mask(ref_path)
    rh, rw = fg.shape
    vase_cx, vase_profile = extract_vase_half_profile(fg, y_top_px=174)

    # 3D bouquet coordinates matching approved Step 1 sketch at theta = 0°
    flowers_3d = [
        {"name": "burgundy", "x": 107.0, "y": 40.5,  "z":  18.0, "outer_r": 25.0, "c_rx": 6.8, "c_ry": 5.8, "tilt_y": 0.88, "yaw0_deg": -20.0, "center_fill": (52, 42, 34)},
        {"name": "red",      "x": 101.5, "y": 86.0,  "z":  10.0, "outer_r": 24.0, "c_rx": 6.4, "c_ry": 5.4, "tilt_y": 0.90, "yaw0_deg": -14.0, "center_fill": (58, 44, 32)},
        {"name": "yellow",   "x":  76.5, "y": 14.5,  "z":  -2.0, "outer_r": 27.0, "c_rx": 8.4, "c_ry": 4.0, "tilt_y": 0.52, "yaw0_deg":   4.0, "center_fill": (16, 14, 16)},
        {"name": "pink",     "x":  59.5, "y": 53.0,  "z":  -8.0, "outer_r": 26.5, "c_rx": 7.4, "c_ry": 6.0, "tilt_y": 0.84, "yaw0_deg":  14.0, "center_fill": (16, 14, 16)},
        {"name": "white",    "x":  68.0, "y": 96.0,  "z": -14.0, "outer_r": 23.0, "c_rx": 6.2, "c_ry": 5.6, "tilt_y": 1.02, "yaw0_deg":   8.0, "center_fill": (255, 255, 255)},
        {"name": "peach",    "x":  73.5, "y": 139.0, "z": -18.0, "outer_r": 24.5, "c_rx": 7.0, "c_ry": 5.4, "tilt_y": 0.82, "yaw0_deg":  10.0, "center_fill": (16, 14, 16)},
    ]

    font = ImageFont.load_default()
    angles = list(range(0, 360, step_deg))
    all_frames = []
    key_frames = []
    key_angles = {0, 45, 90, 135, 180, 225, 270, 315}

    for theta in angles:
        im = render_sketch_at_angle(theta, vase_cx, vase_profile, flowers_3d, rw, rh, scale=2)
        im.save(frames_dir / f"sketch_{theta:03d}.png")
        all_frames.append(im)
        if theta in key_angles:
            key_frames.append((theta, im))

    # 1. Full 72-sketch contact sheet (9 columns x 8 rows)
    cols, rows = 9, 8
    tw, th = 156, 312
    sheet72 = Image.new("RGB", (cols * tw, rows * th), (255, 255, 255))
    sd = ImageDraw.Draw(sheet72)
    for idx, (theta, im) in enumerate(zip(angles, all_frames)):
        r, c = divmod(idx, cols)
        ox, oy = c * tw, r * th
        res = im.resize((tw - 10, th - 28), Image.Resampling.LANCZOS)
        sheet72.paste(res, (ox + 5, oy + 22))
        sd.rectangle([ox, oy, ox + tw, oy + 20], fill=(26, 30, 38))
        sd.text((ox + 8, oy + 4), f"{theta:03d}°", fill=(246, 248, 252), font=font)
    sheet72_p = out_dir / "all_72_sketches_sheet.png"
    sheet72.save(sheet72_p)

    # 2. Key 8-angle sheet (4x2) for crisp high-res inspection
    kw, kh = 280, 560
    sheet8 = Image.new("RGB", (4 * kw, 2 * kh), (255, 255, 255))
    kd = ImageDraw.Draw(sheet8)
    for idx, (theta, im) in enumerate(key_frames):
        r, c = divmod(idx, 4)
        ox, oy = c * kw, r * kh
        res = im.resize((kw - 16, kh - 40), Image.Resampling.LANCZOS)
        sheet8.paste(res, (ox + 8, oy + 32))
        kd.rectangle([ox, oy, ox + kw, oy + 26], fill=(26, 30, 38))
        kd.text((ox + 12, oy + 7), f"VIEW {theta:03d}°", fill=(246, 248, 252), font=font)
    sheet8_p = out_dir / "key_8_angles_sheet.png"
    sheet8.save(sheet8_p)

    # 3. Smooth 360° animated turnaround GIF
    gif_p = out_dir / "flower_vase_360_sketch.gif"
    all_frames[0].save(gif_p, save_all=True, append_images=all_frames[1:], duration=85, loop=0)

    print(f"GENERATED {len(angles)} SKETCHES | {sheet72_p} | {sheet8_p} | {gif_p}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2: Generate 72 pure-Python sketches at 5° intervals.")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--step-deg", type=int, default=5)
    args = parser.parse_args()
    run(args.reference, args.output_dir, args.step_deg)


if __name__ == "__main__":
    main()
