"""Universal concentric multi-layer radial assembler (`radial_layers`).

Combines broad, rounded, cupped/drooping Bezier blades (`bezier_petal_blade`) with
a low flattened elliptical center disc (`ellipse_center`) across 2–3 overlapping tiers
with per-ring tilt, arch, droop, length, width, overlap, and base-to-tip vertex color gradient.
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
    outer_radius: float = 0.185,
    center_radius_x: float = 0.042,
    center_radius_y: float = 0.036,
    center_height: float = 0.011,
    petal_hex: str = "#F7CB10",
    petal_base_hex: str | None = None,
    center_hex: str = "#1B110D",
    center_rim_hex: str | None = None,
    halo_hex: str | None = None,
    mat_petal=None,
    mat_center=None,
    mat_halo=None,
    seed: int = 42,
    collection=None,
):
    """Build a natural, 3-tier overlapping rounded-blade radial assembly facing +Z."""
    import bpy
    import bmesh

    rng = random.Random(seed)
    base_hex = petal_base_hex if petal_base_hex else _shade_hex(petal_hex, 0.78)
    rim_hex = center_rim_hex if center_rim_hex else _shade_hex(center_hex, 1.85)

    tip_rgba = _hex_to_rgba_linear(petal_hex)
    base_rgba = _hex_to_rgba_linear(base_hex)
    core_rgba = _hex_to_rgba_linear(center_hex)
    rim_rgba = _hex_to_rgba_linear(rim_hex)
    halo_rgba = _hex_to_rgba_linear(halo_hex) if halo_hex else None

    bm = bmesh.new()
    col_layer = bm.loops.layers.color.new("Col")

    # Flattened perspective center disc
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
        rings=6,
        mat_core=1,
        mat_halo=2,
    )

    # 3 overlapping concentric tiers:
    #   Tier 0 (outer): long, broad, gently arching & drooping soft-tipped blades
    #   Tier 1 (middle): slightly shorter, fuller, overlapping between outer blades
    #   Tier 2 (inner collar): short, cupped upright ring framing the dark center disc
    tiers = [
        {
            "count": 20,
            "length": outer_radius * 0.80,
            "width": outer_radius * 0.30,
            "thickness": outer_radius * 0.022,
            "cup_depth": outer_radius * 0.018,
            "arch_height": outer_radius * 0.055,
            "droop_drop": outer_radius * 0.095,
            "tip_roundness": 0.92,
            "tilt_deg": 4.0,
            "offset_r": center_radius_x * 0.72,
            "offset_z": -0.004,
            "phase_deg": 0.0,
            "base_darken": 0.86,
        },
        {
            "count": 18,
            "length": outer_radius * 0.68,
            "width": outer_radius * 0.27,
            "thickness": outer_radius * 0.020,
            "cup_depth": outer_radius * 0.020,
            "arch_height": outer_radius * 0.050,
            "droop_drop": outer_radius * 0.045,
            "tip_roundness": 0.90,
            "tilt_deg": 13.0,
            "offset_r": center_radius_x * 0.70,
            "offset_z": 0.004,
            "phase_deg": 9.5,
            "base_darken": 0.92,
        },
        {
            "count": 14,
            "length": outer_radius * 0.34,
            "width": outer_radius * 0.19,
            "thickness": outer_radius * 0.018,
            "cup_depth": outer_radius * 0.016,
            "arch_height": outer_radius * 0.032,
            "droop_drop": outer_radius * 0.006,
            "tip_roundness": 0.88,
            "tilt_deg": 28.0,
            "offset_r": center_radius_x * 0.68,
            "offset_z": 0.009,
            "phase_deg": 14.0,
            "base_darken": 0.76,
        },
    ]

    for tier in tiers:
        cnt = int(tier["count"])
        phase = math.radians(tier["phase_deg"])
        t_base = tuple(base_rgba[k] * tier["base_darken"] if k < 3 else 1.0 for k in range(4))
        for k in range(cnt):
            ang = phase + (2.0 * math.pi * k / cnt) + rng.uniform(-0.045, 0.045)
            tilt = math.radians(tier["tilt_deg"] + rng.uniform(-3.0, 3.0))
            length = tier["length"] * rng.uniform(0.93, 1.05)
            width = tier["width"] * rng.uniform(0.93, 1.06)
            droop = tier["droop_drop"] * rng.uniform(0.82, 1.22)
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
