#!/usr/bin/env python3
"""Universal scene/image ingest, foreground isolation, and geometric triage analyzer.

100% general — contains zero object-specific names or hardcoded templates.
Uses Pillow + NumPy (no mandatory OpenCV dependency).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image


def extract_foreground_mask(rgba: np.ndarray, bg_tolerance: int = 24) -> np.ndarray:
    alpha = rgba[:, :, 3]
    if np.mean(alpha < 245) > 0.05:
        return alpha > 128

    rgb = rgba[:, :, :3].astype(np.int16)
    h, w = rgb.shape[:2]
    border = np.concatenate(
        [rgb[0, :, :], rgb[h - 1, :, :], rgb[:, 0, :], rgb[:, w - 1, :]],
        axis=0,
    )
    bg_color = np.median(border, axis=0)
    dist = np.linalg.norm(rgb - bg_color, axis=2)
    return dist > bg_tolerance


def extract_palette(rgb: np.ndarray, mask: np.ndarray, n_colors: int = 8) -> list[dict]:
    fg = rgb[mask]
    if len(fg) == 0:
        return []
    sample_n = min(len(fg), 60000)
    if len(fg) > sample_n:
        idx = np.linspace(0, len(fg) - 1, sample_n, dtype=int)
        fg = fg[idx]
    side = int(np.ceil(np.sqrt(len(fg))))
    padded = np.zeros((side * side, 3), dtype=np.uint8)
    padded[: len(fg)] = fg
    q = Image.fromarray(padded.reshape(side, side, 3), "RGB").quantize(
        colors=n_colors, method=Image.Quantize.MEDIANCUT
    )
    pal = q.getpalette() or []
    counts = sorted(q.getcolors(maxcolors=n_colors * 4) or [], key=lambda x: x[0], reverse=True)
    total = max(1, sum(c for c, _ in counts))
    out = []
    for c, ci in counts[:n_colors]:
        r, g, b = int(pal[ci * 3]), int(pal[ci * 3 + 1]), int(pal[ci * 3 + 2])
        out.append(
            {
                "hex": f"#{r:02X}{g:02X}{b:02X}",
                "rgb": [r, g, b],
                "srgb_norm": [round(r / 255.0, 4), round(g / 255.0, 4), round(b / 255.0, 4)],
                "ratio": round(c / total, 4),
            }
        )
    return out


def compute_symmetry_x(crop_mask: np.ndarray) -> float:
    if crop_mask.size == 0:
        return 0.0
    flipped = np.fliplr(crop_mask)
    inter = np.logical_and(crop_mask, flipped).sum()
    union = np.logical_or(crop_mask, flipped).sum()
    return float(inter / union) if union else 0.0


def estimate_lighting(rgb: np.ndarray, mask: np.ndarray) -> dict:
    """Estimate primary light direction from foreground luminance centroid offset."""
    if not np.any(mask):
        return {"estimated_direction": "front_top", "azimuth_deg": -25.0, "elevation_deg": 40.0}
    lum = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    ys, xs = np.where(mask)
    cx, cy = xs.mean(), ys.mean()
    weights = lum[mask]
    w_sum = max(1e-6, float(weights.sum()))
    lx = float((xs * weights).sum() / w_sum)
    ly = float((ys * weights).sum() / w_sum)
    dx = (lx - cx) / max(1.0, float(xs.max() - xs.min()))
    dy = (ly - cy) / max(1.0, float(ys.max() - ys.min()))
    horiz = "left" if dx < -0.02 else ("right" if dx > 0.02 else "center")
    vert = "upper" if dy < -0.02 else ("lower" if dy > 0.02 else "mid")
    az = float(np.clip(-dx * 160.0, -75.0, 75.0))
    el = float(np.clip(38.0 - dy * 90.0, 15.0, 70.0))
    return {
        "estimated_direction": f"{vert}_{horiz}",
        "luminance_offset_xy": [round(dx, 4), round(dy, 4)],
        "azimuth_deg": round(az, 1),
        "elevation_deg": round(el, 1),
    }


def extract_horizontal_profile(mask_crop: np.ndarray, samples: int = 24) -> list[list[float]]:
    """Return normalized [z_from_bottom, half_width_over_height] samples for rotational/loft fitting."""
    h, w = mask_crop.shape
    profile = []
    for i in range(samples):
        t = i / max(1, samples - 1)  # 0=bottom, 1=top
        row = int(round((1.0 - t) * (h - 1)))
        row = max(0, min(h - 1, row))
        xs = np.where(mask_crop[row])[0]
        if len(xs) == 0:
            half_w = 0.0
        else:
            half_w = (float(xs.max() - xs.min()) + 1.0) * 0.5 / max(1.0, float(h))
        profile.append([round(t, 4), round(half_w, 4)])
    return profile


def detect_layout(mask: np.ndarray) -> str:
    """Roughly classify layout as single_object vs multi_object."""
    col_has_fg = mask.any(axis=0)
    gaps = 0
    in_fg = False
    for val in col_has_fg:
        if val and not in_fg:
            gaps += 1
            in_fg = True
        elif not val:
            in_fg = False
    return "single_object" if gaps <= 1 else "multi_object"


def analyze_scene(image_path: Path, output_dir: Path, asset_name: str, bg_tolerance: int = 24) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    img = Image.open(image_path).convert("RGBA")
    rgba = np.array(img)
    mask = extract_foreground_mask(rgba, bg_tolerance=bg_tolerance)

    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        raise ValueError(f"No foreground pixels detected in {image_path}")

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    crop_mask = mask[y0 : y1 + 1, x0 : x1 + 1]
    crop_rgb = rgba[y0 : y1 + 1, x0 : x1 + 1, :3]

    # Split lower vs upper region symmetry hint (generic geometric heuristic)
    mid_row = bh // 2
    sym_full = compute_symmetry_x(crop_mask)
    sym_lower = compute_symmetry_x(crop_mask[mid_row:, :])
    sym_upper = compute_symmetry_x(crop_mask[:mid_row, :])

    mask_path = output_dir / f"{asset_name}_mask.png"
    Image.fromarray((mask.astype(np.uint8) * 255), "L").save(mask_path)

    # Save tight foreground crop (white background for easy visual comparison)
    crop_white = Image.new("RGB", (bw, bh), (255, 255, 255))
    fg_rgba = Image.fromarray(rgba[y0 : y1 + 1, x0 : x1 + 1], "RGBA")
    crop_white.paste(fg_rgba, mask=Image.fromarray((crop_mask.astype(np.uint8) * 255), "L"))
    crop_path = output_dir / f"{asset_name}_crop.png"
    crop_white.save(crop_path)

    lower_profile = extract_horizontal_profile(crop_mask[mid_row:, :], samples=20)
    lighting = estimate_lighting(crop_rgb, crop_mask)
    palette_full = extract_palette(crop_rgb, crop_mask, n_colors=8)
    palette_lower = extract_palette(crop_rgb[mid_row:, :], crop_mask[mid_row:, :], n_colors=4)
    palette_upper = extract_palette(crop_rgb[:mid_row, :], crop_mask[:mid_row, :], n_colors=6)

    analysis = {
        "schema_version": "1.0",
        "asset_name": asset_name,
        "source_image": str(image_path.resolve()),
        "mask_image": str(mask_path.resolve()),
        "crop_image": str(crop_path.resolve()),
        "layout": detect_layout(crop_mask),
        "image_size": {"width": int(img.width), "height": int(img.height)},
        "bbox": {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "width": bw, "height": bh},
        "aspect_ratio_w_over_h": round(bw / max(1, bh), 4),
        "fill_ratio": round(float(crop_mask.sum() / max(1, bw * bh)), 4),
        "symmetry": {
            "full_x": round(sym_full, 4),
            "lower_half_x": round(sym_lower, 4),
            "upper_half_x": round(sym_upper, 4),
        },
        "lighting": lighting,
        "palette_full": palette_full,
        "palette_lower": palette_lower,
        "palette_upper": palette_upper,
        "lower_half_profile_rz": lower_profile,
        "triage_hints": {
            "lower_is_rotational_candidate": bool(sym_lower >= 0.80),
            "upper_has_chromatic_clusters": bool(len(palette_upper) >= 3),
        },
    }

    (output_dir / "scene_analysis.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")
    return analysis


def main() -> None:
    parser = argparse.ArgumentParser(description="Universal image analyzer for img2bpy.")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--asset-name", required=True)
    parser.add_argument("--bg-tolerance", type=int, default=24)
    args = parser.parse_args()

    res = analyze_scene(args.image, args.output_dir, args.asset_name, args.bg_tolerance)
    print(
        f"ANALYSIS OK | layout={res['layout']} | aspect={res['aspect_ratio_w_over_h']} "
        f"| sym_lower={res['symmetry']['lower_half_x']} | sym_upper={res['symmetry']['upper_half_x']} "
        f"| light={res['lighting']['estimated_direction']}"
    )


if __name__ == "__main__":
    main()
