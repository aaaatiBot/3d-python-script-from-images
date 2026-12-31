#!/usr/bin/env python3
"""Analyze a reference image and emit asset_spec.json + foreground alpha mask.

Uses only Pillow and NumPy (no OpenCV required).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image


def extract_foreground_mask(rgba: np.ndarray, bg_tolerance: int = 28) -> np.ndarray:
    """Return boolean foreground mask from an RGBA numpy array."""
    alpha = rgba[:, :, 3]
    # If the image already carries meaningful transparency, trust alpha.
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


def extract_palette(rgb: np.ndarray, mask: np.ndarray, n_colors: int = 6) -> list[dict]:
    """Quantize foreground pixels into dominant hex/sRGB palette entries."""
    fg_pixels = rgb[mask]
    if len(fg_pixels) == 0:
        return []

    sample_count = min(len(fg_pixels), 50000)
    if len(fg_pixels) > sample_count:
        idx = np.linspace(0, len(fg_pixels) - 1, sample_count, dtype=int)
        fg_pixels = fg_pixels[idx]

    side = int(np.ceil(np.sqrt(len(fg_pixels))))
    padded = np.zeros((side * side, 3), dtype=np.uint8)
    padded[: len(fg_pixels)] = fg_pixels
    img = Image.fromarray(padded.reshape(side, side, 3), mode="RGB")
    quantized = img.quantize(colors=n_colors, method=Image.Quantize.MEDIANCUT)
    palette = quantized.getpalette() or []
    counts = quantized.getcolors(maxcolors=n_colors * 4) or []
    counts.sort(key=lambda item: item[0], reverse=True)

    total = max(1, sum(c for c, _ in counts))
    result = []
    for count, color_idx in counts[:n_colors]:
        r = palette[color_idx * 3]
        g = palette[color_idx * 3 + 1]
        b = palette[color_idx * 3 + 2]
        result.append(
            {
                "hex": f"#{r:02X}{g:02X}{b:02X}",
                "rgb": [int(r), int(g), int(b)],
                "srgb_norm": [round(r / 255.0, 4), round(g / 255.0, 4), round(b / 255.0, 4)],
                "ratio": round(count / total, 4),
            }
        )
    return result


def compute_symmetry_score(crop_mask: np.ndarray) -> float:
    """Compute horizontal mirror symmetry score in [0, 1]."""
    if crop_mask.size == 0:
        return 0.0
    flipped = np.fliplr(crop_mask)
    inter = np.logical_and(crop_mask, flipped).sum()
    union = np.logical_or(crop_mask, flipped).sum()
    return float(inter / union) if union else 0.0


def analyze_image(image_path: Path, output_dir: Path, asset_name: str, bg_tolerance: int = 28) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    img = Image.open(image_path).convert("RGBA")
    rgba = np.array(img)
    mask = extract_foreground_mask(rgba, bg_tolerance=bg_tolerance)

    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        raise ValueError(f"No foreground pixels detected in {image_path} (try adjusting --bg-tolerance).")

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    bbox_w = x1 - x0 + 1
    bbox_h = y1 - y0 + 1
    crop_mask = mask[y0 : y1 + 1, x0 : x1 + 1]

    aspect_ratio = bbox_w / max(1, bbox_h)
    fill_ratio = float(crop_mask.sum() / max(1, bbox_w * bbox_h))
    symmetry_x = compute_symmetry_score(crop_mask)
    palette = extract_palette(rgba[:, :, :3], mask, n_colors=6)

    mask_path = output_dir / f"{asset_name}_mask.png"
    Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(mask_path)

    spec = {
        "asset_name": asset_name,
        "source_image": str(image_path.resolve()),
        "mask_image": str(mask_path.resolve()),
        "image_size": {"width": int(img.width), "height": int(img.height)},
        "bbox": {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "width": bbox_w, "height": bbox_h},
        "aspect_ratio_w_over_h": round(aspect_ratio, 4),
        "fill_ratio": round(fill_ratio, 4),
        "horizontal_symmetry": round(symmetry_x, 4),
        "palette": palette,
        "recommended_mode": "parametric_props" if symmetry_x >= 0.72 else "hybrid_reference_projection",
    }

    spec_path = output_dir / "asset_spec.json"
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze reference image for Blender script generation.")
    parser.add_argument("--image", required=True, type=Path, help="Path to reference image.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory to write spec and mask.")
    parser.add_argument("--asset-name", required=True, help="Asset identifier (snake_case).")
    parser.add_argument("--bg-tolerance", type=int, default=28, help="Background color distance tolerance.")
    args = parser.parse_args()

    spec = analyze_image(args.image, args.output_dir, args.asset_name, args.bg_tolerance)
    print(f"Saved asset_spec.json and {args.asset_name}_mask.png to {args.output_dir}")
    print(f"Aspect (W/H): {spec['aspect_ratio_w_over_h']} | Fill: {spec['fill_ratio']} | Symmetry: {spec['horizontal_symmetry']}")


if __name__ == "__main__":
    main()
