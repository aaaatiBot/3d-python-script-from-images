"""Universal radial array generator (`radial_array`).

Constructs a curved, cupped, volumetric 3D blade/petal/pod and arrays it
around a central axis across one or more concentric rings with tilts, jitter,
and optional domed center disc (flowers, gears, spokes, turbine blades, crowns).
"""

from __future__ import annotations

import math
import random


def _append_curved_blade(
    bm,
    length: float,
    width: float,
    thickness: float,
    cup_depth: float,
    arch_height: float,
    angle_z: float,
    tilt_rad: float,
    offset_r: float,
    offset_z: float,
    length_segs: int = 5,
    mat_index: int = 0,
):
    from mathutils import Matrix, Vector

    rot_tilt = Matrix.Rotation(-tilt_rad, 3, "X")
    rot_z = Matrix.Rotation(angle_z, 3, "Z")

    top_rows = []
    bot_rows = []
    for i in range(length_segs + 1):
        u = i / float(length_segs)  # 0=base, 1=tip
        y = offset_r + u * length
        # Smooth organic width taper: narrow base, wide mid, softly pointed tip
        w_scale = math.sin(math.pi * (u ** 0.72)) * 0.92 + 0.14 * (1.0 - u)
        half_w = width * 0.5 * w_scale
        z_arch = offset_z + math.sin(math.pi * u) * arch_height - (u ** 2.2) * arch_height * 0.45
        th = thickness * (1.0 - 0.55 * u)

        # 3 vertices across blade width (left, center, right) for cupped 3D thickness
        t_row = []
        b_row = []
        for s in (-1.0, 0.0, 1.0):
            x = s * half_w
            cup = cup_depth * (s * s) * math.sin(math.pi * u)
            p_top = rot_z @ (rot_tilt @ Vector((x, y, z_arch + cup + th * 0.5)))
            p_bot = rot_z @ (rot_tilt @ Vector((x, y, z_arch + cup - th * 0.5)))
            t_row.append(bm.verts.new(p_top))
            b_row.append(bm.verts.new(p_bot))
        top_rows.append(t_row)
        bot_rows.append(b_row)

    for i in range(length_segs):
        for j in range(2):
            f_top = bm.faces.new((top_rows[i][j], top_rows[i][j + 1], top_rows[i + 1][j + 1], top_rows[i + 1][j]))
            f_top.material_index = mat_index
            f_bot = bm.faces.new((bot_rows[i][j + 1], bot_rows[i][j], bot_rows[i + 1][j], bot_rows[i + 1][j + 1]))
            f_bot.material_index = mat_index
        # Side walls
        f_left = bm.faces.new((bot_rows[i][0], top_rows[i][0], top_rows[i + 1][0], bot_rows[i + 1][0]))
        f_left.material_index = mat_index
        f_right = bm.faces.new((top_rows[i][2], bot_rows[i][2], bot_rows[i + 1][2], top_rows[i + 1][2]))
        f_right.material_index = mat_index

    # Base and tip caps
    for j in range(2):
        bm.faces.new((bot_rows[0][j], bot_rows[0][j + 1], top_rows[0][j + 1], top_rows[0][j])).material_index = mat_index
        bm.faces.new((top_rows[-1][j], top_rows[-1][j + 1], bot_rows[-1][j + 1], bot_rows[-1][j])).material_index = mat_index


def build_radial_disc_assembly(
    name: str,
    outer_radius: float = 0.14,
    center_radius: float = 0.042,
    center_height: float = 0.024,
    ring_configs: list[dict] | None = None,
    mat_blade=None,
    mat_center=None,
    mat_halo=None,
    seed: int = 42,
    collection=None,
):
    """Build a reusable multi-ring volumetric radial archetype facing +Z.

    Each entry in ring_configs:
      count, length, width, thickness, tilt_deg, arch_height, offset_r, offset_z, phase_deg
    """
    import bpy
    import bmesh

    rng = random.Random(seed)
    if ring_configs is None:
        ring_configs = [
            {
                "count": 22,
                "length": outer_radius * 0.78,
                "width": outer_radius * 0.21,
                "thickness": outer_radius * 0.036,
                "tilt_deg": 6.0,
                "arch_height": outer_radius * 0.08,
                "offset_r": center_radius * 0.72,
                "offset_z": 0.0,
                "phase_deg": 0.0,
            },
            {
                "count": 18,
                "length": outer_radius * 0.68,
                "width": outer_radius * 0.18,
                "thickness": outer_radius * 0.032,
                "tilt_deg": 18.0,
                "arch_height": outer_radius * 0.09,
                "offset_r": center_radius * 0.66,
                "offset_z": outer_radius * 0.015,
                "phase_deg": 10.0,
            },
        ]

    bm = bmesh.new()

    # Center volumetric dome (mat_index = 1) + optional halo ring (mat_index = 2)
    dome_segs = 20
    dome_rings = 6
    d_rows = []
    for ri in range(dome_rings + 1):
        t = ri / float(dome_rings)
        rad = max(0.002, center_radius * math.cos(t * math.pi * 0.5))
        z = center_height * math.sin(t * math.pi * 0.5)
        row = []
        for s in range(dome_segs):
            ang = 2.0 * math.pi * s / dome_segs
            bump = 1.0 + 0.04 * math.sin(ang * 7.0 + ri * 2.1)
            row.append(bm.verts.new((math.cos(ang) * rad * bump, math.sin(ang) * rad * bump, z)))
        d_rows.append(row)

    for ri in range(dome_rings):
        mat_idx = 2 if (mat_halo is not None and ri == 0) else 1
        for s in range(dome_segs):
            sn = (s + 1) % dome_segs
            f = bm.faces.new((d_rows[ri][s], d_rows[ri][sn], d_rows[ri + 1][sn], d_rows[ri + 1][s]))
            f.material_index = mat_idx
    bm.faces.new(d_rows[-1]).material_index = 1
    bm.faces.new(list(reversed(d_rows[0]))).material_index = 1

    # Radial blades (mat_index = 0)
    for cfg in ring_configs:
        cnt = int(cfg["count"])
        phase = math.radians(cfg.get("phase_deg", 0.0))
        for k in range(cnt):
            ang = phase + (2.0 * math.pi * k / cnt) + rng.uniform(-0.04, 0.04)
            tilt = math.radians(cfg.get("tilt_deg", 8.0) + rng.uniform(-3.0, 3.0))
            length = cfg["length"] * rng.uniform(0.92, 1.06)
            width = cfg["width"] * rng.uniform(0.92, 1.06)
            _append_curved_blade(
                bm=bm,
                length=length,
                width=width,
                thickness=cfg.get("thickness", 0.005),
                cup_depth=width * 0.14,
                arch_height=cfg.get("arch_height", 0.01),
                angle_z=ang,
                tilt_rad=tilt,
                offset_r=cfg.get("offset_r", center_radius * 0.7),
                offset_z=cfg.get("offset_z", 0.0),
                length_segs=4,
                mat_index=0,
            )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = True

    obj = bpy.data.objects.new(name, mesh)
    if mat_blade is not None:
        obj.data.materials.append(mat_blade)
    if mat_center is not None:
        obj.data.materials.append(mat_center)
    if mat_halo is not None:
        obj.data.materials.append(mat_halo)
    target_coll = collection if collection is not None else bpy.context.scene.collection
    target_coll.objects.link(obj)
    return obj
