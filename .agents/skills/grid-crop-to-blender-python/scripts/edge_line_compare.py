#!/usr/bin/env python3
"""Contour-based outer-silhouette Line Gate (`edge_line_compare.py`).

Extracts ONLY the clean OUTER SILHOUETTE CONTOUR (morphological dilate - erode on
foreground mask) — ignoring noisy internal shading edges — and computes:
  - Overall + per-region (vessel vs bouquet) Contour Precision / Recall / F1
  - Bidirectional Chamfer distance (pixels)
  - RGB contour overlay (green=matched, red=ref-only, blue=render-only)
Pure NumPy + Pillow.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image


def dilate_bool(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    out = mask.copy()
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx == 0 and dy == 0:
                continue
            shifted = np.zeros_like(mask)
            sy0, sy1 = max(0, dy), mask.shape[0] + min(0, dy)
            sx0, sx1 = max(0, dx), mask.shape[1] + min(0, dx)
            dy0, dy1 = max(0, -dy), mask.shape[0] + min(0, -dy)
            dx0, dx1 = max(0, -dx), mask.shape[1] + min(0, -dx)
            shifted[dy0:dy1, dx0:dx1] = mask[sy0:sy1, sx0:sx1]
            out |= shifted
    return out


def erode_bool(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    return ~dilate_bool(~mask, radius=radius)


def extract_fg_mask(img_path: Path, size: tuple[int, int] | None = None, bg_tol: int = 18) -> np.ndarray:
    im = Image.open(img_path).convert("RGBA")
    if size is not None and im.size != size:
        im = im.resize(size, Image.Resampling.LANCZOS)
    arr = np.array(im)
    alpha = arr[:, :, 3]
    if np.mean(alpha < 245) > 0.05:
        return alpha > 128
    rgb = arr[:, :, :3].astype(np.int16)
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    return np.linalg.norm(rgb - bg, axis=2) > bg_tol


def outer_silhouette_contour(fg_mask: np.ndarray) -> np.ndarray:
    """Morphological outer contour: dilate(1) AND NOT erode(1)."""
    return np.logical_and(dilate_bool(fg_mask, 1), ~erode_bool(fg_mask, 1))


def chamfer_distance_px(a: np.ndarray, b: np.ndarray, max_pts: int = 3500) -> float:
    ya, xa = np.where(a)
    yb, xb = np.where(b)
    if len(xa) == 0 or len(xb) == 0:
        return 999.0
    pa = np.stack([xa, ya], axis=1).astype(np.float32)
    pb = np.stack([xb, yb], axis=1).astype(np.float32)
    if len(pa) > max_pts:
        pa = pa[np.linspace(0, len(pa) - 1, max_pts, dtype=int)]
    if len(pb) > max_pts:
        pb = pb[np.linspace(0, len(pb) - 1, max_pts, dtype=int)]

    def mean_nn(src, dst):
        mins = []
        for i in range(0, len(src), 256):
            chunk = src[i : i + 256, None, :] - dst[None, :, :]
            d2 = np.sum(chunk * chunk, axis=-1)
            mins.append(np.sqrt(np.min(d2, axis=1)))
        return float(np.mean(np.concatenate(mins)))

    return 0.5 * (mean_nn(pa, pb) + mean_nn(pb, pa))


def score_contour_pair(ref_c: np.ndarray, ren_c: np.ndarray, tol_px: int = 2) -> dict:
    ref_dil = dilate_bool(ref_c, tol_px)
    ren_dil = dilate_bool(ren_c, tol_px)
    rc = max(1, int(ref_c.sum()))
    nc = max(1, int(ren_c.sum()))
    recall = int(np.logical_and(ref_c, ren_dil).sum()) / rc
    precision = int(np.logical_and(ren_c, ref_dil).sum()) / nc
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-6)
    ch = chamfer_distance_px(ref_c, ren_c)
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "chamfer_px": round(ch, 3),
    }


def compare_contours(ref_path: Path, ren_path: Path, out_dir: Path, tol_px: int = 2, f1_target: float = 0.90) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    target_size = Image.open(ren_path).size
    ref_fg = extract_fg_mask(ref_path, size=target_size)
    ren_fg = extract_fg_mask(ren_path, size=target_size)

    ref_c = outer_silhouette_contour(ref_fg)
    ren_c = outer_silhouette_contour(ren_fg)

    overall = score_contour_pair(ref_c, ren_c, tol_px=tol_px)

    # Split into generic upper (bouquet) vs lower (vessel) regions
    h = target_size[1]
    split_y = int(round(h * 0.45))
    bouquet = score_contour_pair(ref_c[:split_y, :], ren_c[:split_y, :], tol_px=tol_px)
    vessel = score_contour_pair(ref_c[split_y:, :], ren_c[split_y:, :], tol_px=tol_px)

    ref_line_p = out_dir / "ref_lines.png"
    ren_line_p = out_dir / "ren_lines.png"
    Image.fromarray((~ref_c).astype(np.uint8) * 255, "L").save(ref_line_p)
    Image.fromarray((~ren_c).astype(np.uint8) * 255, "L").save(ren_line_p)

    ov = np.full((target_size[1], target_size[0], 3), 255, dtype=np.uint8)
    ren_dil = dilate_bool(ren_c, tol_px)
    ref_dil = dilate_bool(ref_c, tol_px)
    ov[np.logical_and(ref_c, ~ren_dil)] = [220, 45, 45]
    ov[np.logical_and(ren_c, ~ref_dil)] = [45, 95, 225]
    ov[np.logical_and(ref_c, ren_dil)] = [28, 175, 72]
    ov_p = out_dir / "line_overlay.png"
    Image.fromarray(ov, "RGB").save(ov_p)

    report = {
        "gate": "Gate L (Outer Silhouette Contour)",
        "pass": bool(overall["f1"] >= f1_target),
        "edge_precision": overall["precision"],
        "edge_recall": overall["recall"],
        "edge_f1": overall["f1"],
        "chamfer_distance_px": overall["chamfer_px"],
        "f1_target": f1_target,
        "regions": {
            "bouquet_upper": bouquet,
            "vessel_lower": vessel,
        },
        "ref_lines_path": str(ref_line_p.resolve()),
        "ren_lines_path": str(ren_line_p.resolve()),
        "line_overlay_path": str(ov_p.resolve()),
    }
    (out_dir / "line_gate_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Outer silhouette contour-based Line Gate.")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--render", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--tol-px", type=int, default=2)
    args = parser.parse_args()

    r = compare_contours(args.reference, args.render, args.output_dir, tol_px=args.tol_px)
    print(
        f"CONTOUR GATE ({'PASS' if r['pass'] else 'FAIL'}): overall_F1={r['edge_f1']:.4f} "
        f"| vessel_F1={r['regions']['vessel_lower']['f1']:.4f} ({r['regions']['vessel_lower']['chamfer_px']:.2f}px) "
        f"| bouquet_F1={r['regions']['bouquet_upper']['f1']:.4f} ({r['regions']['bouquet_upper']['chamfer_px']:.2f}px)"
    )


if __name__ == "__main__":
    main()
