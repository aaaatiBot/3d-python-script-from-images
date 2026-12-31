#!/usr/bin/env python3
"""Adaptive pixel-diff subdivision loop (`pixel_diff_subdivide_loop.py`).

Given a locked reference crop and a matching Blender render:
  1. Computes locked-canvas pixel diff (IoU, SSIM, Lab DeltaE mean/p95, PSNR, edge match).
  2. Identifies the highest-error sub-regions.
  3. Recursively subdivides failing regions into semantic/grid sub-crops saved on disk.
  4. Emits pixel_diff_report.json with per-subcrop metrics and repair recommendations.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from compare_crops import compare_locked, fit_locked_canvas, load_rgba_mask, srgb_to_lab


def run_subdivision(
    ref_path: Path,
    ren_path: Path,
    output_dir: Path,
    canvas_size: int = 512,
    de_threshold: float = 12.0,
    max_subcrops: int = 6,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    sub_dir = output_dir / "subcrops"
    sub_dir.mkdir(parents=True, exist_ok=True)

    root_report = compare_locked(
        ref_path=ref_path,
        ren_path=ren_path,
        canvas_size=canvas_size,
        output_json=output_dir / "root_compare.json",
        heatmap_path=output_dir / "diff_heatmap.png",
        overlay_path=output_dir / "diff_overlay.png",
        ref_locked_path=output_dir / "ref_locked.png",
        ren_locked_path=output_dir / "ren_locked.png",
    )

    ref_rgba, ref_mask = load_rgba_mask(ref_path)
    ren_rgba, ren_mask = load_rgba_mask(ren_path)
    ref_c, ref_m = fit_locked_canvas(ref_rgba, ref_mask, canvas_size=canvas_size)
    ren_c, ren_m = fit_locked_canvas(ren_rgba, ren_mask, canvas_size=canvas_size)
    de_map = np.linalg.norm(srgb_to_lab(ref_c) - srgb_to_lab(ren_c), axis=-1)

    subcrop_reports = []
    failing = [r for r in root_report["top_failing_subregions"] if r["mean_delta_e"] > de_threshold][:max_subcrops]
    for idx, reg in enumerate(failing):
        x0, y0, x1, y1 = reg["bbox_px"]
        ref_sub = ref_c[y0:y1, x0:x1]
        ren_sub = ren_c[y0:y1, x0:x1]
        m_sub = np.logical_or(ref_m[y0:y1, x0:x1], ren_m[y0:y1, x0:x1])
        de_sub = de_map[y0:y1, x0:x1]
        cell_mean = float(de_sub[m_sub].mean()) if np.any(m_sub) else 0.0
        cell_p95 = float(np.percentile(de_sub[m_sub], 95)) if np.any(m_sub) else 0.0

        r_p = sub_dir / f"sub_{idx+1}_ref.png"
        n_p = sub_dir / f"sub_{idx+1}_ren.png"
        Image.fromarray(ref_sub, "RGB").save(r_p)
        Image.fromarray(ren_sub, "RGB").save(n_p)

        # Recommend targeted repair action based on location
        cx = 0.5 * (x0 + x1) / canvas_size
        cy = 0.5 * (y0 + y1) / canvas_size
        is_center = (0.30 <= cx <= 0.70) and (0.30 <= cy <= 0.70)
        action = (
            "Refine center oval aspect ratio, tilt angle, size (25-28%), and dark brown/black rim."
            if is_center
            else "Refine individual blade thickness/flatness, tip rounding, overlap droop, and base-to-tip gradient."
        )
        subcrop_reports.append({
            "subcrop_id": f"sub_{idx+1}",
            "cell": reg["cell"],
            "bbox_px": reg["bbox_px"],
            "mean_delta_e": round(cell_mean, 2),
            "p95_delta_e": round(cell_p95, 2),
            "region_type": "center_oval" if is_center else "petal_or_crevice",
            "repair_action": action,
            "ref_subcrop": str(r_p.resolve()),
            "ren_subcrop": str(n_p.resolve()),
        })

    full_report = {
        "root": root_report,
        "subcrop_count": len(subcrop_reports),
        "subcrops": subcrop_reports,
    }
    (output_dir / "pixel_diff_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    return full_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Adaptive pixel-diff subdivision analyzer.")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--render", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--canvas-size", type=int, default=512)
    args = parser.parse_args()

    rep = run_subdivision(args.reference, args.render, args.output_dir, args.canvas_size)
    rr = rep["root"]
    print(
        f"SUBDIVISION DONE | subcrops={rep['subcrop_count']} | IoU={rr['mask_iou']:.3f} "
        f"| SSIM={rr['ssim']:.3f} | dE={rr['mean_delta_e']:.1f} (p95={rr['p95_delta_e']:.1f}) "
        f"| PSNR={rr['psnr_db']:.1f}dB | edge={rr['edge_match']:.3f}"
    )


if __name__ == "__main__":
    main()
