#!/usr/bin/env python3
"""Locked-canvas pixel-by-pixel crop comparator (`compare_crops.py`).

Normalizes BOTH reference crop and Blender render to the EXACT same pixel canvas
(default 512x512, upscaling small crops cleanly) and computes:
  - Silhouette/alpha mask IoU
  - Pixel Lab DeltaE (mean & 95th percentile)
  - Pixel MSE, PSNR, and windowed SSIM
  - Sobel edge orientation/magnitude match
  - Top failing 4x4 sub-regions for adaptive subdivision
  - Diff heatmap PNG + 50/50 overlay PNG
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.float32) / 255.0
    lin = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    x = lin[..., 0] * 0.4124564 + lin[..., 1] * 0.3575761 + lin[..., 2] * 0.1804375
    y = lin[..., 0] * 0.2126729 + lin[..., 1] * 0.7151522 + lin[..., 2] * 0.0721750
    z = lin[..., 0] * 0.0193339 + lin[..., 1] * 0.1191920 + lin[..., 2] * 0.9503041
    xyz = np.stack([x / 0.95047, y / 1.0, z / 1.08883], axis=-1)
    eps, kappa = 0.008856, 903.3
    f = np.where(xyz > eps, np.cbrt(np.maximum(xyz, 0.0)), (kappa * xyz + 16.0) / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], axis=-1)


def load_rgba_mask(path: Path, bg_tol: int = 24) -> tuple[np.ndarray, np.ndarray]:
    arr = np.array(Image.open(path).convert("RGBA"))
    alpha = arr[:, :, 3]
    if np.mean(alpha < 245) > 0.05:
        mask = alpha > 128
    else:
        rgb = arr[:, :, :3].astype(np.int16)
        h, w = rgb.shape[:2]
        border = np.concatenate([rgb[0], rgb[h - 1], rgb[:, 0], rgb[:, w - 1]], axis=0)
        bg = np.median(border, axis=0)
        mask = np.linalg.norm(rgb - bg, axis=2) > bg_tol
    return arr, mask


def fit_locked_canvas(rgba: np.ndarray, mask: np.ndarray, canvas_size: int = 512, fill_frac: float = 0.90) -> tuple[np.ndarray, np.ndarray]:
    """Crop tightly to foreground bbox and SCALE (upscale or downscale) to fill locked canvas."""
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return np.full((canvas_size, canvas_size, 3), 255, dtype=np.uint8), np.zeros((canvas_size, canvas_size), dtype=bool)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    crop_rgb = rgba[y0 : y1 + 1, x0 : x1 + 1, :3]
    crop_m = mask[y0 : y1 + 1, x0 : x1 + 1]
    h, w = crop_m.shape
    scale = (canvas_size * fill_frac) / max(w, h, 1)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))

    res_rgb = np.array(Image.fromarray(crop_rgb, "RGB").resize((nw, nh), Image.Resampling.LANCZOS))
    res_m = np.array(Image.fromarray((crop_m.astype(np.uint8) * 255), "L").resize((nw, nh), Image.Resampling.NEAREST)) > 128

    canvas = np.full((canvas_size, canvas_size, 3), 255, dtype=np.uint8)
    m_canvas = np.zeros((canvas_size, canvas_size), dtype=bool)
    ox = (canvas_size - nw) // 2
    oy = (canvas_size - nh) // 2
    sub = canvas[oy : oy + nh, ox : ox + nw]
    sub[res_m] = res_rgb[res_m]
    m_canvas[oy : oy + nh, ox : ox + nw] = res_m
    return canvas, m_canvas


def windowed_ssim(a_gray: np.ndarray, b_gray: np.ndarray, block: int = 32) -> float:
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    h, w = a_gray.shape
    vals = []
    for y in range(0, h - block + 1, block):
        for x in range(0, w - block + 1, block):
            pa = a_gray[y : y + block, x : x + block]
            pb = b_gray[y : y + block, x : x + block]
            mu_a, mu_b = float(pa.mean()), float(pb.mean())
            va, vb = float(pa.var()), float(pb.var())
            cov = float(((pa - mu_a) * (pb - mu_b)).mean())
            num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)
            den = (mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2)
            vals.append(num / max(den, 1e-6))
    return float(max(0.0, min(1.0, np.mean(vals)))) if vals else 0.0


def edge_match_score(a_gray: np.ndarray, b_gray: np.ndarray) -> float:
    gx_a = np.abs(np.diff(a_gray, axis=1, prepend=a_gray[:, :1]))
    gy_a = np.abs(np.diff(a_gray, axis=0, prepend=a_gray[:1, :]))
    ea = np.hypot(gx_a, gy_a).ravel()
    gx_b = np.abs(np.diff(b_gray, axis=1, prepend=b_gray[:, :1]))
    gy_b = np.abs(np.diff(b_gray, axis=0, prepend=b_gray[:1, :]))
    eb = np.hypot(gx_b, gy_b).ravel()
    den = float(np.linalg.norm(ea) * np.linalg.norm(eb))
    return float(np.dot(ea, eb) / den) if den > 1e-6 else 0.0


def find_failing_subregions(delta_e_map: np.ndarray, union_mask: np.ndarray, grid: int = 4) -> list[dict]:
    h, w = delta_e_map.shape
    ch, cw = h // grid, w // grid
    regions = []
    for gy in range(grid):
        for gx in range(grid):
            y0, y1 = gy * ch, (gy + 1) * ch
            x0, x1 = gx * cw, (gx + 1) * cw
            m = union_mask[y0:y1, x0:x1]
            if float(m.mean()) < 0.04:
                continue
            cell_de = float(delta_e_map[y0:y1, x0:x1][m].mean())
            regions.append({
                "cell": [gx, gy],
                "bbox_px": [x0, y0, x1, y1],
                "fg_fraction": round(float(m.mean()), 4),
                "mean_delta_e": round(cell_de, 2),
            })
    regions.sort(key=lambda r: r["mean_delta_e"], reverse=True)
    return regions[:6]


def compare_locked(
    ref_path: Path,
    ren_path: Path,
    canvas_size: int = 512,
    output_json: Path | None = None,
    heatmap_path: Path | None = None,
    overlay_path: Path | None = None,
    ref_locked_path: Path | None = None,
    ren_locked_path: Path | None = None,
) -> dict:
    ref_rgba, ref_mask = load_rgba_mask(ref_path)
    ren_rgba, ren_mask = load_rgba_mask(ren_path)

    ref_c, ref_m = fit_locked_canvas(ref_rgba, ref_mask, canvas_size=canvas_size)
    ren_c, ren_m = fit_locked_canvas(ren_rgba, ren_mask, canvas_size=canvas_size)

    if ref_locked_path:
        ref_locked_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(ref_c, "RGB").save(ref_locked_path)
    if ren_locked_path:
        ren_locked_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(ren_c, "RGB").save(ren_locked_path)

    inter = np.logical_and(ref_m, ren_m)
    union = np.logical_or(ref_m, ren_m)
    iou = float(inter.sum() / max(1, union.sum()))

    ref_lab = srgb_to_lab(ref_c)
    ren_lab = srgb_to_lab(ren_c)
    de_map = np.linalg.norm(ref_lab - ren_lab, axis=-1)
    fg_de = de_map[union] if np.any(union) else np.array([100.0])
    mean_de = float(np.mean(fg_de))
    p95_de = float(np.percentile(fg_de, 95))

    mse = float(np.mean((ref_c.astype(np.float32) - ren_c.astype(np.float32)) ** 2))
    psnr = float(20.0 * np.log10(255.0 / np.sqrt(max(mse, 1e-6))))

    ref_gray = (0.2126 * ref_c[..., 0] + 0.7152 * ref_c[..., 1] + 0.0722 * ref_c[..., 2]).astype(np.float32)
    ren_gray = (0.2126 * ren_c[..., 0] + 0.7152 * ren_c[..., 1] + 0.0722 * ren_c[..., 2]).astype(np.float32)
    ssim_val = windowed_ssim(ref_gray, ren_gray, block=32)
    edge_score = edge_match_score(ref_gray, ren_gray)

    if heatmap_path:
        norm = np.clip(de_map / 55.0, 0.0, 1.0)
        r = np.clip(norm * 2.0, 0.0, 1.0)
        g = np.clip(1.0 - np.abs(norm - 0.5) * 2.0, 0.0, 1.0)
        b = np.clip(1.0 - norm * 2.0, 0.0, 1.0)
        heat = (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)
        heatmap_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(heat, "RGB").save(heatmap_path)

    if overlay_path:
        ov = np.clip(0.5 * ref_c.astype(np.float32) + 0.5 * ren_c.astype(np.float32), 0, 255).astype(np.uint8)
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(ov, "RGB").save(overlay_path)

    top_fail = find_failing_subregions(de_map, union, grid=4)
    passed = bool(iou >= 0.97 and ssim_val >= 0.95 and mean_de <= 5.0)
    report = {
        "canvas_size": canvas_size,
        "status": "PASS" if passed else ("WARN" if iou >= 0.75 and ssim_val >= 0.70 else "FAIL"),
        "mask_iou": round(iou, 4),
        "ssim": round(ssim_val, 4),
        "mean_delta_e": round(mean_de, 2),
        "p95_delta_e": round(p95_de, 2),
        "mse": round(mse, 2),
        "psnr_db": round(psnr, 2),
        "edge_match": round(edge_score, 4),
        "top_failing_subregions": top_fail,
    }
    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Locked-canvas pixel-by-pixel crop comparator.")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--render", required=True, type=Path)
    parser.add_argument("--canvas-size", type=int, default=512)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--heatmap", type=Path, default=None)
    parser.add_argument("--overlay", type=Path, default=None)
    parser.add_argument("--ref-locked", type=Path, default=None)
    parser.add_argument("--ren-locked", type=Path, default=None)
    args = parser.parse_args()

    r = compare_locked(
        args.reference, args.render, args.canvas_size, args.output, args.heatmap, args.overlay, args.ref_locked, args.ren_locked
    )
    print(
        f"LOCKED COMPARE {r['status']} | IoU={r['mask_iou']:.3f} | SSIM={r['ssim']:.3f} "
        f"| dE={r['mean_delta_e']:.1f} (p95={r['p95_delta_e']:.1f}) | PSNR={r['psnr_db']:.1f}dB | edge={r['edge_match']:.3f}"
    )


if __name__ == "__main__":
    main()
