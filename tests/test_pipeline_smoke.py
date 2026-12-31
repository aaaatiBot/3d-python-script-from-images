#!/usr/bin/env python3
"""Smoke test for analyze_reference.py, validate_silhouette.py, and stitch_compare_sheet.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / ".agents" / "skills" / "reference-image-to-blender-python" / "scripts"


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ref = tmp_path / "ref.png"
        img = Image.new("RGB", (256, 256), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([96, 32, 160, 224], fill=(70, 140, 50))
        img.save(ref)

        out_dir = tmp_path / "out"
        subprocess.run(
            [sys.executable, str(SCRIPTS / "analyze_reference.py"), "--image", str(ref), "--output-dir", str(out_dir), "--asset-name", "smoke"],
            check=True,
        )
        spec = json.loads((out_dir / "asset_spec.json").read_text(encoding="utf-8"))
        assert spec["aspect_ratio_w_over_h"] > 0.2, spec
        assert (out_dir / "smoke_mask.png").exists()

        renders_dir = out_dir / "renders"
        renders_dir.mkdir()
        ren = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
        rdraw = ImageDraw.Draw(ren)
        rdraw.rectangle([96, 32, 160, 224], fill=(70, 140, 50, 255))
        ren.save(renders_dir / "front.png")

        metrics_path = out_dir / "mesh_metrics.json"
        metrics_path.write_text(json.dumps({"depth_ratio": 0.42, "is_flat_plane": False}), encoding="utf-8")

        report_path = out_dir / "validation_report.json"
        subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "validate_silhouette.py"),
                "--reference",
                str(out_dir / "smoke_mask.png"),
                "--render",
                str(renders_dir / "front.png"),
                "--blend-metrics",
                str(metrics_path),
                "--output",
                str(report_path),
            ],
            check=True,
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["status"] == "PASS", report
        assert report["silhouette_iou"] > 0.95, report

        sheet_path = out_dir / "comparison_sheet.png"
        subprocess.run(
            [
                sys.executable,
                str(SCRIPTS / "stitch_compare_sheet.py"),
                "--reference",
                str(ref),
                "--renders-dir",
                str(renders_dir),
                "--output",
                str(sheet_path),
            ],
            check=True,
        )
        assert sheet_path.exists()
        print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
