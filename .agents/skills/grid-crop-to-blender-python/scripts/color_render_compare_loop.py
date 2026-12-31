#!/usr/bin/env python3
"""Stage 4 — Color & gradient render-compare summary & proof sheet (`color_render_compare_loop.py`).

Combines outputs of Stages 1–3 with rendered Blender views into:
  - `color_gradient_comparison_sheet.png`
  - Unified `validation_report.json` with Shape Gate, 5° Consistency, Material Detection, and Color Gate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def assemble_deliverables(
    ref_p: Path,
    line_art_p: Path,
    rot_proof_p: Path,
    front_p: Path,
    threeq_p: Path,
    side_p: Path,
    heatmap_p: Path,
    line_gate_json: Path,
    seig_report_json: Path,
    rotation_json: Path,
    mat_light_json: Path,
    sheet_out: Path,
    report_out: Path,
) -> dict:
    lg = json.loads(line_gate_json.read_text(encoding="utf-8"))
    sr = json.loads(seig_report_json.read_text(encoding="utf-8"))
    rot = json.loads(rotation_json.read_text(encoding="utf-8"))
    ml = json.loads(mat_light_json.read_text(encoding="utf-8"))

    ga = sr["gate_a_front_pixel_match"]
    gb = sr["gate_b_3d_consistency"]

    tiles = [
        ("1. REFERENCE PNG", ref_p),
        ("2. CLEAN LINE ART", line_art_p),
        ("3. 0/45/90° DEDUCTION", rot_proof_p),
        (f"4. FRONT (IoU={ga['mask_iou']:.3f})", front_p),
        ("5. 3/4 (45°) 3D VIEW", threeq_p),
        ("6. SIDE (90°) 3D VIEW", side_p),
        (f"7. DIFF HEATMAP (dE={ga['mean_delta_e']:.1f})", heatmap_p),
    ]
    tw, th = 300, 560
    sheet = Image.new("RGB", (tw * len(tiles), th), (242, 244, 247))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for i, (label, path) in enumerate(tiles):
        im = Image.open(path).convert("RGB")
        scale = min((tw - 14) / im.width, (th - 46) / im.height)
        nw, nh = max(1, int(im.width * scale)), max(1, int(im.height * scale))
        resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
        bg = Image.new("RGB", (tw, th - 34), (255, 255, 255))
        bg.paste(resized, ((tw - nw) // 2, (th - 34 - nh) // 2))
        sheet.paste(bg, (i * tw, 34))
        draw.rectangle([i * tw, 0, (i + 1) * tw, 34], fill=(24, 28, 36))
        draw.text((i * tw + 8, 11), label, fill=(246, 248, 252), font=font)
    sheet_out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(sheet_out)

    unified = {
        "pipeline": "Clean Line Art -> 5° Rotation Deduction (72 views) -> Material/Light -> Color Compare",
        "shape_gate": {
            "overall_contour_f1": lg["edge_f1"],
            "chamfer_px": lg["chamfer_distance_px"],
            "vessel_f1": lg["regions"]["vessel_lower"]["f1"],
            "bouquet_f1": lg["regions"]["bouquet_upper"]["f1"],
            "pass": lg["pass"],
        },
        "rotation_5deg_consistency": {
            "total_views_checked": rot["total_views_checked"],
            "vessel_circularity": rot["vessel_circularity"],
            "vase_symmetry_error": gb["vase_rotational_symmetry_error"],
            "bouquet_depth_width_ratio": gb["bouquet_depth_width_ratio"],
            "pass": gb["pass"],
        },
        "material_detection": ml,
        "color_pixel_gate": ga,
        "final_pass": bool(lg["pass"] and gb["pass"] and ga["pass"]),
    }
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(unified, indent=2), encoding="utf-8")
    return unified


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: Assemble color/gradient comparison sheet & final report.")
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--seig-dir", required=True, type=Path)
    parser.add_argument("--sheet-out", required=True, type=Path)
    parser.add_argument("--report-out", required=True, type=Path)
    args = parser.parse_args()

    wd, sd = args.work_dir, args.seig_dir
    res = assemble_deliverables(
        ref_p=sd / "ref_white.png",
        line_art_p=wd / "stage1" / "line_art_reference.png",
        rot_proof_p=wd / "stage2" / "rotation_proof_0_45_90.png",
        front_p=sd / "front.png",
        threeq_p=sd / "three_quarter_45.png",
        side_p=sd / "side_90.png",
        heatmap_p=sd / "front_diff_heatmap.png",
        line_gate_json=sd / "line_gate" / "line_gate_report.json",
        seig_report_json=sd / "validation_report.json",
        rotation_json=wd / "stage2" / "rotation_72_report.json",
        mat_light_json=wd / "stage3" / "material_light_profile.json",
        sheet_out=args.sheet_out,
        report_out=args.report_out,
    )
    print(f"STAGE 4 DONE | final_pass={res['final_pass']} | sheet={args.sheet_out}")


if __name__ == "__main__":
    main()
