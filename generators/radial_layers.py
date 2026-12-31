"""Universal concentric multi-layer radial assembler (`radial_layers`).

Builds natural, thin, slightly flat, overlapping soft-pointed/rounded Bezier blades
(`bezier_petal_blade`) with a small tilted dark elliptical center (`ellipse_center`),
subtle droop/cup posture, dark overlap crevices, and golden-base -> pale-tip gradient.
"""

from __future__ import annotations

import math
import random

from generators.bezier_petal_blade import append_rounded_bezier_blade
from generators.ellipse_center import append_flattened_center_disc


def _hex_to_rgba_linear(hex_color: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0

    def to_lin(c: float) -> float:
        return ((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92

    return (to_lin(r), to_lin(g), to_lin(b), alpha)


def _shade_hex(hex_color: str, factor: float) -> str:
    h = hex_color.lstrip("#")
    r = max(0, min(255, int(int(h[0:2], 16) * factor)))
    g = max(0, min(255, int(int(h[2:4], 16) * factor)))
    b = max(0, min(255, int(int(h[4:6], 16) * factor)))
    return f"#{r:02X}{g:02X}{b:02X}"


def build_layered_radial_flower(
    name: str,
    outer_radius: float = 0.182,
    center_radius_x: float = 0.030,
    center_radius_y: float = 0.022,
    center_height: float = 0.007,
    petal_hex: str = "#FFE940",
    petal_base_hex: str | None = "#D89A04",
    center_hex: str = "#160C08",
    center_rim_hex: str | None = "#4A2E0E",
    halo_hex: str | None = None,
    mat_petal=None,
    mat_center=None,
    mat_halo=None,
    seed: int = 42,
    collection=None,
):
    """Build a thin, overlapping, multi-layer radial blossom facing +Z."""
    import bpy
    import bmesh

    rng = random.Random(seed)
    base_hex = petal_base_hex if petal_base_hex else _shade_hex(petal_hex, 0.72)
    rim_hex = center_rim_hex if center_rim_hex else _shade_hex(center_hex, 1.85)

    tip_rgba = _hex_to_rgba_linear(petal_hex)
    base_rgba = _hex_to_rgba_linear(base_hex)
    core_rgba = _hex_to_rgba_linear(center_hex)
    rim_rgba = _hex_to_rgba_linear(rim_hex)
    halo_rgba = _hex_to_rgba_linear(halo_hex) if halo_hex else None

    bm = bmesh.new()
    col_layer = bm.loops.layers.color.new("Col")

    # Small flattened perspective elliptical center disc (~25-27% width)
    append_flattened_center_disc(
        bm=bm,
        color_layer=col_layer,
        radius_x=center_radius_x,
        radius_y=center_radius_y,
        dome_height=center_height,
        core_rgba=core_rgba,
        rim_rgba=rim_rgba,
        halo_rgba=halo_rgba,
        radial_segs=28,
        rings=5,
        mat_core=1,
        mat_halo=2,
    )

    # 3 overlapping natural whorls with golden-angle phyllotaxis offsets & broad soft-rounded tips
    tiers = [
        {
            "count": 20,
            "length": outer_radius * 0.84,
            "width": outer_radius * 0.285,
            "thickness": outer_radius * 0.011,
            "cup_depth": outer_radius * 0.012,
            "arch_height": outer_radius * 0.044,
            "droop_drop": outer_radius * 0.110,
            "tip_roundness": 0.96,
            "tilt_deg": 2.5,
            "offset_r": center_radius_x * 0.74,
            "offset_z": -0.004,
            "phase_deg": 0.0,
            "base_darken": 0.64,
        },
        {
            "count": 16,
            "length": outer_radius * 0.72,
            "width": outer_radius * 0.255,
            "thickness": outer_radius * 0.010,
            "cup_depth": outer_radius * 0.014,
            "arch_height": outer_radius * 0.040,
            "droop_drop": outer_radius * 0.052,
            "tip_roundness": 0.95,
            "tilt_deg": 11.5,
            "offset_r": center_radius_x * 0.72,
            "offset_z": 0.003,
            "phase_deg": 137.508,
            "base_darken": 0.80,
        },
        {
            "count": 12,
            "length": outer_radius * 0.32,
            "width": outer_radius * 0.165,
            "thickness": outer_radius * 0.009,
            "cup_depth": outer_radius * 0.011,
            "arch_height": outer_radius * 0.024,
            "droop_drop": outer_radius * 0.004,
            "tip_roundness": 0.92,
            "tilt_deg": 24.0,
            "offset_r": center_radius_x * 0.70,
            "offset_z": 0.007,
            "phase_deg": 275.016,
            "base_darken": 0.58,
        },
    ]

    for tier in tiers:
        cnt = int(tier["count"])
        phase = math.radians(tier["phase_deg"])
        t_base = tuple(base_rgba[k] * tier["base_darken"] if k < 3 else 1.0 for k in range(4))
        for k in range(cnt):
            ang = phase + (2.0 * math.pi * k / cnt) + rng.uniform(-0.055, 0.055)
            # Slightly stronger droop on the front/lower half (-Y) for natural bouquet gravity
            front_droop_boost = 1.0 + 0.32 * max(0.0, -math.sin(ang))
            tilt = math.radians(tier["tilt_deg"] + rng.uniform(-3.5, 3.5))
            length = tier["length"] * rng.uniform(0.91, 1.07)
            width = tier["width"] * rng.uniform(0.90, 1.08)
            droop = tier["droop_drop"] * front_droop_boost * rng.uniform(0.85, 1.18)
            append_rounded_bezier_blade(
                bm=bm,
                color_layer=col_layer,
                length=length,
                width=width,
                thickness=tier["thickness"],
                cup_depth=tier["cup_depth"],
                arch_height=tier["arch_height"],
                droop_drop=droop,
                tip_roundness=tier["tip_roundness"],
                angle_z=ang,
                tilt_rad=tilt,
                offset_r=tier["offset_r"],
                offset_z=tier["offset_z"],
                base_rgba=t_base,
                tip_rgba=tip_rgba,
                length_segs=7,
                width_segs=4,
                mat_index=0,
            )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = True

    obj = bpy.data.objects.new(name, mesh)
    if mat_petal is not None:
        obj.data.materials.append(mat_petal)
    if mat_center is not None:
        obj.data.materials.append(mat_center)
    if mat_halo is not None:
        obj.data.materials.append(mat_halo)
    target_coll = collection if collection is not None else bpy.context.scene.collection
    target_coll.objects.link(obj)
    return obj
