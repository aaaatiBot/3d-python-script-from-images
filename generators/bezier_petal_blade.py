"""Universal smooth rounded/obovate Bezier blade generator (`bezier_petal_blade`).

Replaces spiky triangular cones with genuine broad, soft-tipped, cupped, arching/drooping
3D blades with smooth bevel thickness and optional base-to-tip vertex color gradient.
Works for flower petals, leaves, feathers, fins, fan blades, and soft curved shells.
"""

from __future__ import annotations

import math


def obovate_width_factor(u: float, tip_roundness: float = 0.85, base_width: float = 0.32, widest_u: float = 0.62) -> float:
    """Smooth rounded/obovate width profile in [0, 1] along blade length u in [0, 1].

    Unlike linear/sine-spiky cones, keeps generous width past the midpoint and rounds
    smoothly into a soft elliptical arc at u -> 1.
    """
    u = max(0.0, min(1.0, u))
    if u <= widest_u:
        t = u / max(1e-6, widest_u)
        # Smooth ease-out expansion from narrow base to broad shoulder
        return base_width + (1.0 - base_width) * (1.0 - (1.0 - t) ** 1.8)
    # Soft rounded tip arc (elliptical semicircle curve, never a sharp needle)
    t = (u - widest_u) / max(1e-6, 1.0 - widest_u)
    exp = 0.42 + 0.25 * (1.0 - tip_roundness)  # lower exp = rounder/fuller tip
    return max(0.18 * tip_roundness, (1.0 - t ** (1.0 / exp)) ** 0.55)


def append_rounded_bezier_blade(
    bm,
    color_layer,
    length: float,
    width: float,
    thickness: float,
    cup_depth: float,
    arch_height: float,
    droop_drop: float,
    tip_roundness: float,
    angle_z: float,
    tilt_rad: float,
    offset_r: float,
    offset_z: float,
    base_rgba: tuple[float, float, float, float],
    tip_rgba: tuple[float, float, float, float],
    length_segs: int = 8,
    width_segs: int = 4,
    mat_index: int = 0,
) -> None:
    """Append a single rounded, cupped, drooping volumetric blade with vertex color gradient."""
    from mathutils import Matrix, Vector

    rot_tilt = Matrix.Rotation(-tilt_rad, 3, "X")
    rot_z = Matrix.Rotation(angle_z, 3, "Z")

    top_rows = []
    bot_rows = []
    row_colors = []

    for i in range(length_segs + 1):
        u = i / float(length_segs)
        y = offset_r + u * length
        w_fac = obovate_width_factor(u, tip_roundness=tip_roundness)
        half_w = width * 0.5 * w_fac

        # Longitudinal curve: gentle upward arch near base, smooth downward droop toward tip
        z_curve = offset_z + math.sin(math.pi * (u ** 0.85)) * arch_height - (u ** 2.15) * droop_drop
        th = thickness * (0.90 + 0.25 * math.sin(math.pi * u))

        # Smooth base -> tip RGBA gradient
        c_mix = u ** 0.85
        col = tuple(base_rgba[k] * (1.0 - c_mix) + tip_rgba[k] * c_mix for k in range(4))
        row_colors.append(col)

        t_row = []
        b_row = []
        for j in range(width_segs + 1):
            s = -1.0 + 2.0 * (j / float(width_segs))  # -1..+1 across width
            x = s * half_w
            # Gentle concave cup across width
            cup = cup_depth * (s * s) * math.sin(math.pi * (0.15 + 0.85 * u))
            # Softly pillowed cross-section thickness (thinner near lateral edges)
            edge_taper = 1.0 - 0.55 * (s * s)
            ht = th * 0.5 * edge_taper
            # Round the very last ring inward smoothly
            if i == length_segs:
                ht *= 0.35

            p_top = rot_z @ (rot_tilt @ Vector((x, y, z_curve + cup + ht)))
            p_bot = rot_z @ (rot_tilt @ Vector((x, y, z_curve + cup - ht)))
            t_row.append(bm.verts.new(p_top))
            b_row.append(bm.verts.new(p_bot))

        top_rows.append(t_row)
        bot_rows.append(b_row)

    def paint_face(f, c0, c1):
        f.material_index = mat_index
        if color_layer is not None:
            for loop_idx, loop in enumerate(f.loops):
                loop[color_layer] = c0 if loop_idx in (0, 1) else c1

    for i in range(length_segs):
        c0 = row_colors[i]
        c1 = row_colors[i + 1]
        for j in range(width_segs):
            f_top = bm.faces.new((top_rows[i][j], top_rows[i][j + 1], top_rows[i + 1][j + 1], top_rows[i + 1][j]))
            paint_face(f_top, c0, c1)
            f_bot = bm.faces.new((bot_rows[i][j + 1], bot_rows[i][j], bot_rows[i + 1][j], bot_rows[i + 1][j + 1]))
            paint_face(f_bot, c0, c1)

        # Smooth rounded side walls
        f_l = bm.faces.new((bot_rows[i][0], top_rows[i][0], top_rows[i + 1][0], bot_rows[i + 1][0]))
        paint_face(f_l, c0, c1)
        f_r = bm.faces.new((top_rows[i][width_segs], bot_rows[i][width_segs], bot_rows[i + 1][width_segs], top_rows[i + 1][width_segs]))
        paint_face(f_r, c0, c1)

    # Cap base and rounded tip
    for j in range(width_segs):
        f_base = bm.faces.new((bot_rows[0][j], bot_rows[0][j + 1], top_rows[0][j + 1], top_rows[0][j]))
        paint_face(f_base, row_colors[0], row_colors[0])
        f_tip = bm.faces.new((top_rows[-1][j], top_rows[-1][j + 1], bot_rows[-1][j + 1], bot_rows[-1][j]))
        paint_face(f_tip, row_colors[-1], row_colors[-1])
