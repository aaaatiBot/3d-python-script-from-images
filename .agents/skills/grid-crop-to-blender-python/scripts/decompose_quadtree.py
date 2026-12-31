#!/usr/bin/env python3
"""Universal recursive adaptive quadtree crop decomposer (`decompose_quadtree.py`).

Splits ANY PNG into a recursive tree of foreground-bearing crops saved under crops/
along with scene_tree.json. Zero hardcoded object category names.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image


def compute_fg_mask(rgba: np.ndarray, bg_tolerance: int = 24) -> np.ndarray:
    alpha = rgba[:, :, 3]
    if np.mean(alpha < 245) > 0.05:
        return alpha > 128
    rgb = rgba[:, :, :3].astype(np.int16)
    h, w = rgb.shape[:2]
    border = np.concatenate([rgb[0], rgb[h - 1], rgb[:, 0], rgb[:, w - 1]], axis=0)
    bg = np.median(border, axis=0)
    return np.linalg.norm(rgb - bg, axis=2) > bg_tolerance


def decompose_node(
    rgba: np.ndarray,
    mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    node_id: str,
    depth: int,
    max_depth: int,
    min_size: int,
    variance_thresh: float,
    crops_dir: Path,
) -> dict | None:
    x0, y0, x1, y1 = bbox
    sub_mask = mask[y0:y1, x0:x1]
    fg_ratio = float(sub_mask.mean()) if sub_mask.size else 0.0
    if fg_ratio < 0.04:
        return None

    sub_rgba = rgba[y0:y1, x0:x1]
    fg_rgb = sub_rgba[:, :, :3][sub_mask].astype(np.float32)
    color_var = float(np.std(fg_rgb)) if len(fg_rgb) > 0 else 0.0

    h, w = y1 - y0, x1 - x0
    crop_path = crops_dir / f"{node_id}.png"
    Image.fromarray(sub_rgba, "RGBA").save(crop_path)

    node = {
        "id": node_id,
        "depth": depth,
        "bbox_px": [x0, y0, x1, y1],
        "size_px": [w, h],
        "fg_ratio": round(fg_ratio, 4),
        "color_std": round(color_var, 2),
        "crop_path": str(crop_path.resolve()),
        "children": [],
    }

    should_split = (
        depth < max_depth
        and min(w, h) >= min_size * 2
        and color_var >= variance_thresh
    )
    if should_split:
        mx = x0 + w // 2
        my = y0 + h // 2
        quads = [
            ("nw", (x0, y0, mx, my)),
            ("ne", (mx, y0, x1, my)),
            ("sw", (x0, my, mx, y1)),
            ("se", (mx, my, x1, y1)),
        ]
        for qname, qbox in quads:
            child = decompose_node(
                rgba, mask, qbox, f"{node_id}_{qname}", depth + 1, max_depth, min_size, variance_thresh, crops_dir
            )
            if child is not None:
                node["children"].append(child)
    return node


def main() -> None:
    parser = argparse.ArgumentParser(description="Build adaptive recursive crop tree for any PNG.")
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-depth", type=int, default=2)
    parser.add_argument("--min-size", type=int, default=32)
    parser.add_argument("--variance-thresh", type=float, default=18.0)
    args = parser.parse_args()

    crops_dir = args.output_dir / "crops" / "quadtree"
    crops_dir.mkdir(parents=True, exist_ok=True)

    img = Image.open(args.image).convert("RGBA")
    rgba = np.array(img)
    mask = compute_fg_mask(rgba)
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise ValueError("No foreground found.")
    root_box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)

    tree = decompose_node(
        rgba, mask, root_box, "root", 0, args.max_depth, args.min_size, args.variance_thresh, crops_dir
    )
    out = {"source_image": str(args.image.resolve()), "root": tree}
    out_path = args.output_dir / "scene_tree.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved scene_tree.json to {out_path}")


if __name__ == "__main__":
    main()
