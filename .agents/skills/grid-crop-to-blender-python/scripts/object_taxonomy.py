#!/usr/bin/env python3
"""Object identification & structural taxonomy encoder (`object_taxonomy.py`).

Encodes researched botanical / ceramic / geometric anatomy traits so procedural
3D generators match real-world structure instead of generic primitive guesses.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_flower_vase_taxonomy() -> dict:
    return {
        "schema_version": "1.0",
        "scene_summary": "Ceramic amphora/bottle vase holding 6 Gerbera daisy blooms.",
        "identified_objects": [
            {
                "id": "gerbera_daisy_cluster",
                "common_name": "Gerbera daisy",
                "scientific_name": "Gerbera jamesonii",
                "count": 6,
                "color_variants": ["yellow", "pink", "burgundy/maroon", "cream/white", "red", "peach/salmon"],
                "anatomy": {
                    "whorls_layers": "2-3 overlapping concentric rings of ray florets (ligules)",
                    "petal_count_range": [24, 40],
                    "petal_shape": "broad/obovate elongated strap with softly rounded or subtly notched tip (NOT sharp triangles)",
                    "petal_surface": "subtle longitudinal central crease/rib, velvet matte-satin surface",
                    "petal_posture": "inner collar upright/cupped; mid whorl horizontal/slightly arched; outer whorl splaying/drooping outward",
                    "disc_center": "shallow domed central disc (~25-28% of head width) with darker core and contrasting pollen rim ring",
                    "back_structure": "green involucre/calyx receptacle dome with overlapping sepal bracts connected directly to stem",
                    "stems": "slender cylindrical slightly curved green scapes converging into vessel opening",
                },
                "generator_mapping": {
                    "petals_and_disc": "generators/radial_layers.py + bezier_petal_blade.py + ellipse_center.py",
                    "stems": "generators/sweep_curve.py",
                    "calyx": "flattened green UV sphere/dome parented to local -Z of flower head",
                },
            },
            {
                "id": "ceramic_bottle_vase",
                "common_name": "Matte ceramic bottle/amphora vase",
                "material_class": "matte stoneware / glazed earthenware",
                "anatomy": {
                    "rim": "flared rolled collar lip with visible rounded thickness",
                    "neck": "short inset cylindrical/concave neck",
                    "shoulder": "smooth rounded convex shoulder transition",
                    "body": "long gently tapering downward body to flat circular foot",
                    "interior": "hollow recessed dark interior cavity",
                    "symmetry": "strict 360-degree rotational symmetry (side width == front width)",
                    "surface": "warm cream/beige matte ceramic (roughness ~0.55, subtle warm tonal variation)",
                },
                "generator_mapping": {
                    "vessel": "generators/lathe_revolve.py (64 radial segments, hollow interior cavity)",
                },
            },
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Write object taxonomy JSON for flower_vase benchmark.")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    tax = build_flower_vase_taxonomy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(tax, indent=2), encoding="utf-8")
    print(f"Saved object taxonomy to {args.output}")


if __name__ == "__main__":
    main()
