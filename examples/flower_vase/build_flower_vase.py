"""Editable Blender Python build script for examples/flower_vase/ref.png.

v2 upgrade: uses 3-tier rounded/obovate Bezier blades (`bezier_petal_blade`),
flattened perspective elliptical centers (`ellipse_center`), concentric layering
with droop/cup (`radial_layers`), and velvety vertex-color gradients.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from generators.lathe_revolve import build_lathe_mesh
from generators.pattern_and_material import (
    make_surface_material,
    make_vertex_color_material,
    setup_studio_lighting,
)
from generators.radial_layers import build_layered_radial_flower
from generators.sweep_curve import build_sweep_tube

# ---- Named Constants (edit ONLY failing constants during repair iterations) ----
ASSET_NAME = "flower_vase"

VESSEL_COLOR_HEX = "#CBC2AC"
VESSEL_ROUGHNESS = 0.42
VESSEL_COAT_WEIGHT = 0.14
VESSEL_WALL_THICKNESS = 0.030
VESSEL_RADIAL_SEGMENTS = 64
VESSEL_PROFILE_ZR = [
    (0.00, 0.105),
    (0.02, 0.138),
    (0.14, 0.162),
    (0.32, 0.184),
    (0.50, 0.206),
    (0.66, 0.224),
    (0.80, 0.228),
    (0.90, 0.202),
    (0.96, 0.152),
    (1.01, 0.112),
    (1.06, 0.120),
    (1.10, 0.154),
    (1.13, 0.168),
    (1.15, 0.158),
]

STEM_COLOR_HEX = "#4C6629"
STEM_RADIUS_START = 0.011
STEM_RADIUS_END = 0.009

# Base radial flower archetype dimensions (broad rounded obovate petals + low elliptical center)
RADIAL_OUTER_RADIUS = 0.182
CENTER_RADIUS_X = 0.044
CENTER_RADIUS_Y = 0.036
CENTER_HEIGHT = 0.011

# 6 instances:
# (name, head_xyz, rot_xyz_deg, scale, petal_tip_hex, petal_base_hex, center_hex, center_rim_hex, halo_hex, stem_base_xy)
RADIAL_INSTANCES = [
    (
        "Radial_01_TopYellow",
        (0.02, -0.02, 1.91),
        (54.0, 5.0, -6.0),
        1.14,
        "#FFE612",
        "#E5BF0A",
        "#1B100C",
        "#5A3B12",
        None,
        (0.02, 0.01),
    ),
    (
        "Radial_02_UpperRightBurgundy",
        (0.20, 0.02, 1.77),
        (72.0, -16.0, -20.0),
        1.02,
        "#8A0E34",
        "#54051F",
        "#9DA030",
        "#686B1A",
        None,
        (0.05, 0.02),
    ),
    (
        "Radial_03_UpperLeftPink",
        (-0.08, -0.04, 1.71),
        (78.0, 10.0, 12.0),
        1.08,
        "#F2A0C0",
        "#D66E98",
        "#241210",
        "#5E3028",
        None,
        (-0.03, 0.00),
    ),
    (
        "Radial_04_MidRightRed",
        (0.16, -0.01, 1.54),
        (80.0, -12.0, -16.0),
        1.02,
        "#B01208",
        "#6B0703",
        "#322210",
        "#6E4B1E",
        None,
        (0.04, -0.01),
    ),
    (
        "Radial_05_MidLeftWhite",
        (-0.03, -0.06, 1.49),
        (84.0, 6.0, 8.0),
        1.04,
        "#F0EDE6",
        "#D4CEC0",
        "#ACA43A",
        "#787424",
        None,
        (-0.01, -0.02),
    ),
    (
        "Radial_06_LowerLeftPeach",
        (-0.03, -0.08, 1.29),
        (76.0, 8.0, 10.0),
        1.04,
        "#F0B89A",
        "#D68278",
        "#221212",
        "#6A3234",
        "#D97A82",
        (-0.02, -0.03),
    ),
]


def build_asset():
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"

    root = bpy.data.objects.new(ASSET_NAME, None)
    scene.collection.objects.link(root)

    mat_vessel = make_surface_material(
        "VesselCeramic",
        VESSEL_COLOR_HEX,
        roughness=VESSEL_ROUGHNESS,
        coat_weight=VESSEL_COAT_WEIGHT,
        noise_variation=0.045,
        noise_scale=9.0,
    )
    vessel = build_lathe_mesh(
        name="LowerVessel",
        profile_zr=VESSEL_PROFILE_ZR,
        radial_segments=VESSEL_RADIAL_SEGMENTS,
        smooth_subdivisions=3,
        wall_thickness=VESSEL_WALL_THICKNESS,
        cavity_depth_ratio=0.72,
        material=mat_vessel,
    )
    vessel.parent = root

    mat_stem = make_surface_material("StemFoliage", STEM_COLOR_HEX, roughness=0.64, noise_variation=0.06, noise_scale=14.0)
    mat_petal_shared = make_vertex_color_material("PetalVelvet", roughness=0.52, subsurface_weight=0.06, attr_name="Col")
    mat_center_shared = make_vertex_color_material("CenterPollen", roughness=0.88, subsurface_weight=0.02, attr_name="Col")
    mat_halo_shared = make_vertex_color_material("CenterHalo", roughness=0.68, subsurface_weight=0.08, attr_name="Col")

    for idx, (inst_name, head_xyz, rot_deg, scale, tip_hex, base_hex, center_hex, rim_hex, halo_hex, base_xy) in enumerate(RADIAL_INSTANCES):
        hx, hy, hz = head_xyz
        bx, by = base_xy
        ctrl_pts = [
            (bx * 0.55, by * 0.55, 0.86),
            (bx * 0.85, by * 0.85, 1.15),
            ((bx + hx) * 0.52, (by + hy) * 0.52 + 0.02, (1.15 + hz) * 0.50),
            (hx, hy + 0.015, hz - 0.015),
        ]
        stem = build_sweep_tube(
            name=f"Stem_{idx+1}",
            control_points=ctrl_pts,
            radius_start=STEM_RADIUS_START,
            radius_end=STEM_RADIUS_END,
            radial_segments=10,
            samples_per_seg=6,
            material=mat_stem,
        )
        stem.parent = root

        head = build_layered_radial_flower(
            name=inst_name,
            outer_radius=RADIAL_OUTER_RADIUS,
            center_radius_x=CENTER_RADIUS_X,
            center_radius_y=CENTER_RADIUS_Y,
            center_height=CENTER_HEIGHT,
            petal_hex=tip_hex,
            petal_base_hex=base_hex,
            center_hex=center_hex,
            center_rim_hex=rim_hex,
            halo_hex=halo_hex,
            mat_petal=mat_petal_shared,
            mat_center=mat_center_shared,
            mat_halo=mat_halo_shared if halo_hex else None,
            seed=200 + idx,
        )
        head.location = (hx, hy, hz)
        head.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        head.scale = (scale, scale, scale)
        head.parent = root

    setup_studio_lighting(scene, center=(0.0, 0.0, 1.0), scale=1.25, azimuth_deg=-26.0, elevation_deg=38.0, key_energy=95.0)
    return root


if __name__ == "__main__":
    build_asset()
