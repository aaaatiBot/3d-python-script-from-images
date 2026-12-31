#!/usr/bin/env python3
"""Progressive render comparator: IoU, SSIM, Lab DeltaE, luminance/shadow similarity, and depth sanity.

Outputs validation_report.json + diff_heatmap.png with actionable repair diagnostics.
Uses Pillow + NumPy (no mandatory OpenCV dependency).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Vectorized sRGB [0,255] -> CIE Lab (D65)."""
    c = rgb.astype(np.float32) / 255.0
    mask = c > 0.04045
    c_lin = np.where(mask, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    x = c_lin[..., 0] * 0.4124564 + c_lin[..., 1] * 0.3575761 + c_lin[..., 2] * 0.1804375
    y = c_lin[..., 0] * 0.2126729 + c_lin[..., 1] * 0.7151522 + c_lin[..., 2] * 0.0721750
    z = c_lin[..., 0] * 0.0193339 + c_lin[..., 1] * 0.1191920 + c_lin[..., 2] * 0.9503041
    xyz = np.stack([x / 0.95047, y / 1.0, z / 1.08883], axis=-1)
    eps = 0.008856
    kappa = 903.3
    f = np.where(xyz > eps, np.cbrt(np.maximum(xyz, 0.0)), (kappa * xyz + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def load_rgba_and_mask(path: Path, bg_tolerance: int = 24) -> tuple[np.ndarray, np.ndarray]:
    img = Image.open(path).convert("RGBA")
    arr = np.array(img)
    alpha = arr[:, :, 3]
    if np.mean(alpha < 245) > 0.05:
        mask = alpha > 128
    else:
        rgb = arr[:, :, :3].astype(np.int16)
        h, w = rgb.shape[:2]
        border = np.concatenate([rgb[0], rgb[h - 1], rgb[:, 0], rgb[:, w - 1]], axis=0)
        bg = np.median(border, axis=0)
        mask = np.linalg.norm(rgb - bg, axis=2) > bg_tolerance
    return arr, mask


def crop_and_fit(rgba: np.ndarray, mask: np.ndarray, canvas_size: int = 320) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return (
            np.full((canvas_size, canvas_size, 3), 255, dtype=np.uint8),
            np.zeros((canvas_size, canvas_size), dtype=bool),
        )
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    crop_rgb = rgba[y0 : y1 + 1, x0 : x1 + 1, :3]
    crop_m = mask[y0 : y1 + 1, x0 : x1 + 1]
    h, w = crop_m.shape
    scale = (canvas_size * 0.88) / max(w, h, 1)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))

    r_rgb = np.array(Image.fromarray(crop_rgb, "RGB").resize((nw, nh), Image.Resampling.LANCZOS))
    r_m = np.array(Image.fromarray((crop_m.astype(np.uint8) * 255), "L").resize((nw, nh), Image.Resampling.NEAREST)) > 128

    # Composite foreground over white canvas
    canvas = np.full((canvas_size, canvas_size, 3), 255, dtype=np.uint8)
    m_canvas = np.zeros((canvas_size, canvas_size), dtype=bool)
    ox = (canvas_size - nw) // 2
    oy = (canvas_size - nh) // 2
    sub = canvas[oy : oy + nh, ox : ox + nw]
    sub[r_m] = r_rgb[r_m]
    m_canvas[oy : oy + nh, ox : ox + nw] = r_m
    return canvas, m_canvas


def compute_ssim_global(a_gray: np.ndarray, b_gray: np.ndarray) -> float:
    """Compute SSIM between two float32 grayscale images in [0, 255]."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_a = float(a_gray.mean())
    mu_b = float(b_gray.mean())
    sig_a = float(a_gray.var())
    sig_b = float(b_gray.var())
    sig_ab = float(((a_gray - mu_a) * (b_gray - mu_b)).mean())
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * sig_ab + c2)
    den = (mu_a**2 + mu_b**2 + c1) * (sig_a + sig_b + c2)
    return float(max(0.0, min(1.0, num / max(den, 1e-6))))


def make_diff_heatmap(ref_rgb: np.ndarray, ren_rgb: np.ndarray, out_path: Path) -> None:
    diff = np.mean(np.abs(ref_rgb.astype(np.float32) - ren_rgb.astype(np.float32)), axis=2)
    norm = np.clip(diff / 90.0, 0.0, 1.0)
    r = np.clip(norm * 2.0, 0.0, 1.0)
    g = np.clip(1.0 - np.abs(norm - 0.5) * 2.0, 0.0, 1.0)
    b = np.clip(1.0 - norm * 2.0, 0.0, 1.0)
    heat = (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(heat, "RGB").save(out_path)


def compare(ref_path: Path, ren_path: Path, metrics_path: Path | None, output_path: Path, heatmap_path: Path | None) -> dict:
    ref_rgba, ref_mask = load_rgba_and_mask(ref_path)
    ren_rgba, ren_mask = load_rgba_and_mask(ren_path)

    ref_rgb, ref_m = crop_and_fit(ref_rgba, ref_mask)
    ren_rgb, ren_m = crop_and_fit(ren_rgba, ren_mask)

    inter = np.logical_and(ref_m, ren_m).sum()
    union = np.logical_or(ref_m, ren_m).sum()
    iou = float(inter / union) if union else 0.0

    # Grayscale SSIM
    ref_gray = (0.2126 * ref_rgb[..., 0] + 0.7152 * ref_rgb[..., 1] + 0.0722 * ref_rgb[..., 2]).astype(np.float32)
    ren_gray = (0.2126 * ren_rgb[..., 0] + 0.7152 * ren_rgb[..., 1] + 0.0722 * ren_rgb[..., 2]).astype(np.float32)
    ssim_val = compute_ssim_global(ref_gray, ren_gray)

    # Lab DeltaE over overlapping foreground pixels
    overlap = np.logical_and(ref_m, ren_m)
    if np.any(overlap):
        ref_lab = srgb_to_lab(ref_rgb[overlap])
        ren_lab = srgb_to_lab(ren_rgb[overlap])
        delta_e = float(np.mean(np.linalg.norm(ref_lab - ren_lab, axis=-1)))
        ref_lum = float(ref_gray[overlap].mean() / 255.0)
        ren_lum = float(ren_gray[overlap].mean() / 255.0)
    else:
        delta_e = 100.0
        ref_lum, ren_lum = 1.0, 0.0

    color_score = max(0.0, min(1.0, 1.0 - delta_e / 55.0))
    lum_sim = max(0.0, min(1.0, 1.0 - abs(ref_lum - ren_lum)))

    depth_ratio = None
    is_flat_plane = False
    depth_score = 1.0
    if metrics_path and metrics_path.exists():
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        depth_ratio = m.get("depth_ratio")
        is_flat_plane = bool(m.get("is_flat_plane", False))
        depth_score = 0.0 if is_flat_plane else (1.0 if (depth_ratio is None or depth_ratio >= 0.20) else 0.6)

    overall = (
        0.30 * iou
        + 0.25 * ssim_val
        + 0.25 * color_score
        + 0.10 * lum_sim
        + 0.10 * depth_score
    )

    hints = []
    if is_flat_plane:
        hints.append("HARD FAIL: flat plane detected (depth_ratio < 0.15). Use volumetric 3D generator.")
    if iou < 0.85:
        hints.append(f"Silhouette IoU={iou:.3f} < 0.85: adjust profile r(z) curve, aspect ratio, or instance positions/scales.")
    if ssim_val < 0.80:
        hints.append(f"SSIM={ssim_val:.3f} < 0.80: refine sub-part density, blade/petal count, curvature, or shadow contrast.")
    if delta_e > 12.0:
        hints.append(f"Mean Lab DeltaE={delta_e:.2f} > 12: update sampled palette sRGB colors or roughness/specular response.")
    if lum_sim < 0.85:
        hints.append(f"Luminance similarity={lum_sim:.3f} < 0.85: tune key/fill light energy and roughness.")

    status = "PASS" if (overall >= 0.90 and not is_flat_plane) else ("WARN" if overall >= 0.72 and not is_flat_plane else "FAIL")

    if heatmap_path is not None:
        make_diff_heatmap(ref_rgb, ren_rgb, heatmap_path)

    report = {
        "status": status,
        "overall_score": round(overall, 4),
        "silhouette_iou": round(iou, 4),
        "ssim": round(ssim_val, 4),
        "mean_lab_delta_e": round(delta_e, 2),
        "color_score": round(color_score, 4),
        "luminance_similarity": round(lum_sim, 4),
        "depth_ratio": depth_ratio,
        "is_flat_plane": is_flat_plane,
        "repair_hints": hints,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Blender render against reference PNG.")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--render", required=True, type=Path)
    parser.add_argument("--blend-metrics", type=Path, default=None)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--heatmap", type=Path, default=None)
    args = parser.parse_args()

    r = compare(args.reference, args.render, args.blend_metrics, args.output, args.heatmap)
    print(
        f"COMPARE {r['status']} | overall={r['overall_score']:.3f} | IoU={r['silhouette_iou']:.3f} "
        f"| SSIM={r['ssim']:.3f} | dE={r['mean_lab_delta_e']:.1f} | lum={r['luminance_similarity']:.3f}"
    )


if __name__ == "__main__":
    main()
