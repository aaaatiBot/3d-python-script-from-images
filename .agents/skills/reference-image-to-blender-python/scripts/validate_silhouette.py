#!/usr/bin/env python3
"""Validate a rendered front view silhouette and 3D mesh metrics against a reference mask."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image


def load_mask(path: Path) -> np.ndarray:
    img = Image.open(path)
    if img.mode == "RGBA":
        arr = np.array(img)[:, :, 3]
    else:
        arr = np.array(img.convert("L"))
    return arr > 128


def crop_to_bbox(mask: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return np.zeros((1, 1), dtype=bool), (0, 0, 0, 0)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return mask[y0 : y1 + 1, x0 : x1 + 1], (x0, y0, x1 - x0 + 1, y1 - y0 + 1)


def normalize_mask(mask: np.ndarray, size: int = 256) -> np.ndarray:
    crop, _ = crop_to_bbox(mask)
    h, w = crop.shape
    scale = (size * 0.85) / max(w, h, 1)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = Image.fromarray((crop.astype(np.uint8) * 255), mode="L").resize((nw, nh), Image.Resampling.NEAREST)
    canvas = np.zeros((size, size), dtype=bool)
    ox = (size - nw) // 2
    oy = (size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = np.array(resized) > 128
    return canvas


def validate(reference_mask_path: Path, render_path: Path, metrics_path: Path | None, output_path: Path) -> dict:
    ref_mask = load_mask(reference_mask_path)
    ren_mask = load_mask(render_path)

    _, (_, _, rw, rh) = crop_to_bbox(ref_mask)
    _, (_, _, bw, bh) = crop_to_bbox(ren_mask)
    ref_aspect = rw / max(1, rh)
    ren_aspect = bw / max(1, bh)
    aspect_error = abs(ref_aspect - ren_aspect) / max(ref_aspect, 1e-6)

    ref_norm = normalize_mask(ref_mask)
    ren_norm = normalize_mask(ren_mask)
    inter = np.logical_and(ref_norm, ren_norm).sum()
    union = np.logical_or(ref_norm, ren_norm).sum()
    iou = float(inter / union) if union else 0.0

    depth_ratio = None
    is_flat_plane = None
    if metrics_path and metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        depth_ratio = metrics.get("depth_ratio")
        is_flat_plane = metrics.get("is_flat_plane")

    issues = []
    if iou < 0.55:
        issues.append(f"Silhouette IoU {iou:.3f} is below hard floor 0.55.")
    elif iou < 0.75:
        issues.append(f"Silhouette IoU {iou:.3f} is below target 0.75.")

    if aspect_error > 0.30:
        issues.append(f"Aspect ratio error {aspect_error:.1%} exceeds hard limit 30%.")
    elif aspect_error > 0.15:
        issues.append(f"Aspect ratio error {aspect_error:.1%} exceeds target 15%.")

    if depth_ratio is not None:
        if depth_ratio < 0.15:
            issues.append(f"Depth ratio {depth_ratio:.3f} < 0.15 (flat plane / billboard detected).")
        elif depth_ratio < 0.30:
            issues.append(f"Depth ratio {depth_ratio:.3f} < 0.30 (low volumetric depth).")

    status = "PASS"
    if iou < 0.55 or aspect_error > 0.30 or (depth_ratio is not None and depth_ratio < 0.15):
        status = "FAIL"
    elif issues:
        status = "WARN"

    report = {
        "status": status,
        "silhouette_iou": round(iou, 4),
        "reference_aspect": round(ref_aspect, 4),
        "render_aspect": round(ren_aspect, 4),
        "aspect_error": round(aspect_error, 4),
        "depth_ratio": depth_ratio,
        "is_flat_plane": is_flat_plane,
        "issues": issues,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate render silhouette and 3D depth metrics.")
    parser.add_argument("--reference", required=True, type=Path, help="Reference binary mask PNG.")
    parser.add_argument("--render", required=True, type=Path, help="Rendered front view PNG (RGBA).")
    parser.add_argument("--blend-metrics", type=Path, default=None, help="mesh_metrics.json from run_blender_build.py.")
    parser.add_argument("--output", required=True, type=Path, help="Output validation_report.json path.")
    args = parser.parse_args()

    report = validate(args.reference, args.render, args.blend_metrics, args.output)
    print(f"VALIDATION {report['status']}: IoU={report['silhouette_iou']} | aspect_err={report['aspect_error']:.1%} | depth_ratio={report['depth_ratio']}")


if __name__ == "__main__":
    main()
