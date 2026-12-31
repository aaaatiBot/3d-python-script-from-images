#!/usr/bin/env python3
"""Pixel color copy + shading-to-depth inference (`color_depth_transfer.py`).

Samples exact CIE Lab / sRGB palette per normalized region and infers a smooth
shading-to-depth / crevice AO hint map from reference luminance & local contrast.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter


def rgb_to_hex(rgb: tuple[int, int, int] | np.ndarray) -> str:
    return f"#{int(rgb[0]):02X}{int(rgb[1]):02X}{int(rgb[2]):02X}"


def sample_region_colors(rgb: np.ndarray, mask: np.ndarray) -> dict:
    px = rgb[mask]
    if len(px) == 0:
        return {"median_hex": "#808080", "dark_hex": "#404040", "bright_hex": "#C0C0C0"}
    lum = 0.2126 * px[:, 0] + 0.7152 * px[:, 1] + 0.0722 * px[:, 2]
    med = np.median(px, axis=0)
    dark = np.median(px[lum <= np.percentile(lum, 20)], axis=0)
    bright = np.median(px[lum >= np.percentile(lum, 82)], axis=0)
    return {
        "median_hex": rgb_to_hex(med),
        "dark_crevice_hex": rgb_to_hex(dark),
        "bright_highlight_hex": rgb_to_hex(bright),
        "mean_luminance": round(float(lum.mean() / 255.0), 4),
        "contrast_std": round(float(lum.std() / 255.0), 4),
    }


def extract_color_depth(ref_path: Path, out_dir: Path, bg_tol: int = 20) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    im = Image.open(ref_path).convert("RGBA")
    arr = np.array(im)
    alpha = arr[:, :, 3]
    if np.mean(alpha < 245) > 0.05:
        fg = alpha > 128
    else:
        rgb_i = arr[:, :, :3].astype(np.int16)
        border = np.concatenate([rgb_i[0], rgb_i[-1], rgb_i[:, 0], rgb_i[:, -1]], axis=0)
        bg = np.median(border, axis=0)
        fg = np.linalg.norm(rgb_i - bg, axis=2) > bg_tol

    rgb = arr[:, :, :3]
    h, w = fg.shape
    gray = Image.fromarray(rgb, "RGB").convert("L")
    gray_blur = np.array(gray.filter(ImageFilter.GaussianBlur(radius=1.0)), dtype=np.float32)

    # Local shading-to-depth cue: darker pockets relative to blurred neighborhood = crevice/valley
    local_mean = np.array(gray.filter(ImageFilter.GaussianBlur(radius=6.0)), dtype=np.float32)
    rel_depth = np.clip(0.5 + (gray_blur - local_mean) / 90.0, 0.0, 1.0)
    rel_depth_u8 = np.where(fg, (rel_depth * 255.0).astype(np.uint8), 128)
    depth_map_path = out_dir / "shading_to_depth_map.png"
    Image.fromarray(rel_depth_u8, "L").save(depth_map_path)

    # Sample generic vertical bands (lower 55% = vessel, upper 45% = bouquet)
    lower_m = np.zeros_like(fg)
    lower_m[int(h * 0.45) :, :] = fg[int(h * 0.45) :, :]
    upper_m = np.zeros_like(fg)
    upper_m[: int(h * 0.45), :] = fg[: int(h * 0.45), :]

    # Sample exact per-zone colors (normalized boxes for the 6 bouquet clusters)
    zone_boxes = {
        "lower_vessel_body": (0.25, 0.52, 0.78, 0.96),
        "lower_vessel_neck_rim": (0.36, 0.44, 0.72, 0.52),
        "upper_zone_1": (0.33, 0.00, 0.74, 0.11),
        "upper_zone_2": (0.56, 0.05, 0.94, 0.17),
        "upper_zone_3": (0.20, 0.08, 0.62, 0.21),
        "upper_zone_4": (0.54, 0.16, 0.92, 0.28),
        "upper_zone_5": (0.30, 0.18, 0.68, 0.33),
        "upper_zone_6": (0.28, 0.31, 0.70, 0.45),
    }
    zones = {}
    for name, (x0f, y0f, x1f, y1f) in zone_boxes.items():
        zm = np.zeros_like(fg)
        x0, x1 = int(x0f * w), int(x1f * w)
        y0, y1 = int(y0f * h), int(y1f * h)
        zm[y0:y1, x0:x1] = fg[y0:y1, x0:x1]
        zones[name] = sample_region_colors(rgb, zm)

    report = {
        "source_image": str(ref_path.resolve()),
        "shading_to_depth_map": str(depth_map_path.resolve()),
        "lower_vessel_overall": sample_region_colors(rgb, lower_m),
        "upper_cluster_overall": sample_region_colors(rgb, upper_m),
        "zones": zones,
        "recommended_ao_strength": 0.42,
        "recommended_vessel_roughness": 0.56,
    }
    (out_dir / "color_depth_profile.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract exact pixel colors and shading-to-depth map.")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    rep = extract_color_depth(args.reference, args.output_dir)
    print(
        f"COLOR/DEPTH OK | vessel={rep['lower_vessel_overall']['median_hex']} "
        f"(dark={rep['lower_vessel_overall']['dark_crevice_hex']}, hi={rep['lower_vessel_overall']['bright_highlight_hex']})"
    )


if __name__ == "__main__":
    main()
