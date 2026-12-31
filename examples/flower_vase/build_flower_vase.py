"""Editable Blender Python build script for examples/flower_vase/ref.png.

Dynamically assembled using universal img2bpy generators:
  - generators.lathe_revolve  (rotational container with inner cavity)
  - generators.sweep_curve    (curved volumetric stems)
  - generators.radial_array   (1 reusable multi-ring radial archetype x 6 instances)
  - generators.pattern_and_material (sampled palette materials + studio lighting)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from generators.lathe_revolve import build_lathe_mesh
from generators.pattern_and_material import make_surface_material, setup_studio_lighting
from generators.radial_array import build_radial_disc_assembly
from generators.sweep_curve import build_sweep_tube

# ---- Named Constants (edit ONLY failing constants during repair iterations) ----
ASSET_NAME = "flower_vase"
TOTAL_HEIGHT = 2.00

# Lower rotational vessel profile: (z, radius) bottom-to-top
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

# Stem bundle
STEM_COLOR_HEX = "#4C6629"
STEM_RADIUS_START = 0.011
STEM_RADIUS_END = 0.009

# Radial archetype base dimensions
RADIAL_OUTER_RADIUS = 0.178
RADIAL_CENTER_RADIUS = 0.048
RADIAL_CENTER_HEIGHT = 0.026

# 6 radial flower instances: (name, head_xyz, rot_xyz_deg, scale, petal_hex, center_hex, halo_hex, stem_base_xy)
RADIAL_INSTANCES = [
    (
        "Radial_01_TopYellow",
        (0.02, -0.02, 1.92),
        (56.0, 4.0, -6.0),
        1.14,
        "#EAB908",
        "#201510",
        None,
        (0.02, 0.01),
    ),
    (
        "Radial_02_UpperRightBurgundy",
        (0.20, 0.02, 1.77),
        (74.0, -16.0, -20.0),
        1.02,
        "#540822",
        "#8D902C",
        None,
        (0.05, 0.02),
    ),
    (
        "Radial_03_UpperLeftPink",
        (-0.08, -0.04, 1.71),
        (80.0, 10.0, 12.0),
        1.08,
        "#DF85AA",
        "#241210",
        None,
        (-0.03, 0.00),
    ),
    (
        "Radial_04_MidRightRed",
        (0.16, -0.01, 1.54),
        (82.0, -12.0, -16.0),
        1.02,
        "#9A0E06",
        "#322210",
        None,
        (0.04, -0.01),
    ),
    (
        "Radial_05_MidLeftWhite",
        (-0.03, -0.06, 1.49),
        (86.0, 6.0, 8.0),
        1.04,
        "#DDD9D0",
        "#ACA43A",
        None,
        (-0.01, -0.02),
    ),
    (
        "Radial_06_LowerLeftPeach",
        (-0.03, -0.08, 1.29),
        (78.0, 8.0, 10.0),
        1.04,
        "#E0A484",
        "#221212",
        "#CC6E74",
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

    # 1. Lower rotational vessel (lathe_revolve)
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

    # 2. Curved stems (sweep_curve) + radial blossoms (radial_array)
    mat_stem = make_surface_material("StemFoliage", STEM_COLOR_HEX, roughness=0.64, noise_variation=0.06, noise_scale=14.0)

    ring_configs = [
        {
            "count": 32,
            "length": RADIAL_OUTER_RADIUS * 0.80,
            "width": RADIAL_OUTER_RADIUS * 0.22,
            "thickness": RADIAL_OUTER_RADIUS * 0.030,
            "tilt_deg": 6.0,
            "arch_height": RADIAL_OUTER_RADIUS * 0.075,
            "offset_r": RADIAL_CENTER_RADIUS * 0.66,
            "offset_z": 0.0,
            "phase_deg": 0.0,
        },
        {
            "count": 26,
            "length": RADIAL_OUTER_RADIUS * 0.68,
            "width": RADIAL_OUTER_RADIUS * 0.18,
            "thickness": RADIAL_OUTER_RADIUS * 0.026,
            "tilt_deg": 18.0,
            "arch_height": RADIAL_OUTER_RADIUS * 0.085,
            "offset_r": RADIAL_CENTER_RADIUS * 0.58,
            "offset_z": RADIAL_OUTER_RADIUS * 0.016,
            "phase_deg": 6.0,
        },
    ]

    for idx, (inst_name, head_xyz, rot_deg, scale, petal_hex, center_hex, halo_hex, base_xy) in enumerate(RADIAL_INSTANCES):
        hx, hy, hz = head_xyz
        bx, by = base_xy
        # Stem anchored inside recessed cavity at z=0.86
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

        mat_petal = make_surface_material(f"Petal_{idx+1}", petal_hex, roughness=0.58, noise_variation=0.05, noise_scale=22.0)
        mat_center = make_surface_material(f"Center_{idx+1}", center_hex, roughness=0.82, noise_variation=0.08, noise_scale=42.0)
        mat_halo = (
            make_surface_material(f"Halo_{idx+1}", halo_hex, roughness=0.62, noise_variation=0.05, noise_scale=28.0)
            if halo_hex
            else None
        )
        head = build_radial_disc_assembly(
            name=inst_name,
            outer_radius=RADIAL_OUTER_RADIUS,
            center_radius=RADIAL_CENTER_RADIUS,
            center_height=RADIAL_CENTER_HEIGHT,
            ring_configs=ring_configs,
            mat_blade=mat_petal,
            mat_center=mat_center,
            mat_halo=mat_halo,
            seed=100 + idx,
        )
        head.location = (hx, hy, hz)
        head.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        head.scale = (scale, scale, scale)
        head.parent = root

    setup_studio_lighting(scene, center=(0.0, 0.0, 1.0), scale=1.25, azimuth_deg=-26.0, elevation_deg=38.0, key_energy=95.0)
    return root


if __name__ == "__main__":
    build_asset()
