#!/usr/bin/env python3
"""Universal Line-Drawing / Edge-Contour Gate (`edge_line_compare.py`).

Extracts clean line drawings from both reference PNG and locked-camera render
using Sobel gradient magnitude + adaptive thresholding + non-max suppression hints,
then computes:
  - Edge Precision / Recall / F1 within `tol_px` pixel tolerance
  - Bidirectional Chamfer distance (pixels)
  - Side-by-side line-drawing comparison image
Pure NumPy + Pillow (zero mandatory OpenCV dependency).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter


def extract_line_drawing(rgb_path: Path, size: tuple[int, int] | None = None, percentile: float = 84.0) -> np.ndarray:
    """Return boolean edge map (H, W) from an image path."""
    im = Image.open(rgb_path).convert("L")
    if size is not None and im.size != size:
        im = im.resize(size, Image.Resampling.LANCZOS)
    im = im.filter(ImageFilter.GaussianBlur(radius=0.8))
    arr = np.array(im, dtype=np.float32)

    gx = np.abs(arr[:, 2:] - arr[:, :-2]) * 0.5
    gy = np.abs(arr[2:, :] - arr[:-2, :]) * 0.5
    mag = np.zeros_like(arr)
    mag[1:-1, 1:-1] = np.hypot(gx[1:-1, :], gy[:, 1:-1])

    nz = mag[mag > 2.5]
    thresh = float(np.percentile(nz, percentile)) if len(nz) > 20 else 18.0
    thresh = max(thresh, 8.0)
    return mag >= thresh


def dilate_bool(mask: np.ndarray, radius: int = 2) -> np.ndarray:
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


def chamfer_distance_approx(a: np.ndarray, b: np.ndarray, max_pts: int = 3500) -> float:
    """Compute approximate bidirectional mean nearest-edge distance in pixels."""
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
        # Chunked Euclidean distance to keep memory low
        mins = []
        step = 256
        for i in range(0, len(src), step):
            chunk = src[i : i + step, None, :] - dst[None, :, :]
            d2 = np.sum(chunk * chunk, axis=-1)
            mins.append(np.sqrt(np.min(d2, axis=1)))
        return float(np.mean(np.concatenate(mins)))

    return 0.5 * (mean_nn(pa, pb) + mean_nn(pb, pa))


def compare_lines(ref_path: Path, ren_path: Path, out_dir: Path, tol_px: int = 2, f1_target: float = 0.90) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ren_im = Image.open(ren_path)
    target_size = ren_im.size

    ref_edges = extract_line_drawing(ref_path, size=target_size, percentile=82.0)
    ren_edges = extract_line_drawing(ren_path, size=target_size, percentile=82.0)

    ref_dil = dilate_bool(ref_edges, radius=tol_px)
    ren_dil = dilate_bool(ren_edges, radius=tol_px)

    ref_cnt = max(1, int(ref_edges.sum()))
    ren_cnt = max(1, int(ren_edges.sum()))
    tp_ref = int(np.logical_and(ref_edges, ren_dil).sum())
    tp_ren = int(np.logical_and(ren_edges, ref_dil).sum())

    recall = tp_ref / ref_cnt
    precision = tp_ren / ren_cnt
    f1 = (2.0 * precision * recall / max(precision + recall, 1e-6))
    chamfer = chamfer_distance_approx(ref_edges, ren_edges)

    # Save white-background crisp line drawings (dark ink lines)
    ref_line_p = out_dir / "ref_lines.png"
    ren_line_p = out_dir / "ren_lines.png"
    Image.fromarray((~ref_edges).astype(np.uint8) * 255, "L").save(ref_line_p)
    Image.fromarray((~ren_edges).astype(np.uint8) * 255, "L").save(ren_line_p)

    # RGB edge overlay: green = matched, red = ref-only missing, blue = render-only extra
    ov = np.full((target_size[1], target_size[0], 3), 255, dtype=np.uint8)
    matched = np.logical_and(ref_edges, ren_dil)
    ref_only = np.logical_and(ref_edges, ~ren_dil)
    ren_only = np.logical_and(ren_edges, ~ref_dil)
    ov[ref_only] = [220, 45, 45]
    ov[ren_only] = [45, 95, 225]
    ov[matched] = [30, 175, 75]
    ov_p = out_dir / "line_overlay.png"
    Image.fromarray(ov, "RGB").save(ov_p)

    report = {
        "gate": "Gate L (Line/Contour)",
        "pass": bool(f1 >= f1_target),
        "edge_precision": round(precision, 4),
        "edge_recall": round(recall, 4),
        "edge_f1": round(f1, 4),
        "f1_target": f1_target,
        "chamfer_distance_px": round(chamfer, 3),
        "tolerance_px": tol_px,
        "ref_edge_pixels": int(ref_edges.sum()),
        "ren_edge_pixels": int(ren_edges.sum()),
        "ref_lines_path": str(ref_line_p.resolve()),
        "ren_lines_path": str(ren_line_p.resolve()),
        "line_overlay_path": str(ov_p.resolve()),
    }
    (out_dir / "line_gate_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Line-drawing / edge-contour gate comparator.")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--render", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--tol-px", type=int, default=2)
    args = parser.parse_args()

    r = compare_lines(args.reference, args.render, args.output_dir, tol_px=args.tol_px)
    print(
        f"LINE GATE ({'PASS' if r['pass'] else 'FAIL'}): F1={r['edge_f1']:.4f} "
        f"(P={r['edge_precision']:.4f}, R={r['edge_recall']:.4f}) | Chamfer={r['chamfer_distance_px']:.2f}px"
    )


if __name__ == "__main__":
    main()
