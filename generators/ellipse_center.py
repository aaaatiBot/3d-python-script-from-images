"""Universal flattened perspective center disc generator (`ellipse_center`).

Creates a low-profile, subtly pebbled elliptical dome with an optional warm pollen
halo ring — avoiding oversized round sphere blobs.
"""

from __future__ import annotations

import math


def append_flattened_center_disc(
    bm,
    color_layer,
    radius_x: float,
    radius_y: float,
    dome_height: float,
    core_rgba: tuple[float, float, float, float],
    rim_rgba: tuple[float, float, float, float],
    halo_rgba: tuple[float, float, float, float] | None = None,
    radial_segs: int = 28,
    rings: int = 6,
    mat_core: int = 1,
    mat_halo: int = 2,
) -> None:
    """Append a low, textured elliptical center disc facing +Z."""
    rows = []
    ring_cols = []

    for ri in range(rings + 1):
        t = ri / float(rings)  # 0=outer edge, 1=center apex
        r_scale = math.cos(t * math.pi * 0.5)
        # Flattened dome profile (much thinner than a sphere!)
        z = dome_height * (math.sin(t * math.pi * 0.5) ** 0.75)
        row = []
        for s in range(radial_segs):
            ang = 2.0 * math.pi * s / radial_segs
            micro = 1.0 + 0.035 * math.sin(ang * 13.0 + ri * 2.7)
            x = math.cos(ang) * radius_x * r_scale * micro
            y = math.sin(ang) * radius_y * r_scale * micro
            z_bumpy = z + 0.0022 * math.sin(ang * 19.0 + ri * 3.1) * (1.0 - 0.5 * (1.0 - t))
            row.append(bm.verts.new((x, y, z_bumpy)))
        rows.append(row)
        c_mix = t ** 0.7
        ring_cols.append(tuple(rim_rgba[k] * (1.0 - c_mix) + core_rgba[k] * c_mix for k in range(4)))

    for ri in range(rings):
        use_halo = (halo_rgba is not None and ri == 0)
        m_idx = mat_halo if use_halo else mat_core
        c0 = halo_rgba if use_halo else ring_cols[ri]
        c1 = halo_rgba if use_halo else ring_cols[ri + 1]
        for s in range(radial_segs):
            sn = (s + 1) % radial_segs
            f = bm.faces.new((rows[ri][s], rows[ri][sn], rows[ri + 1][sn], rows[ri + 1][s]))
            f.material_index = m_idx
            if color_layer is not None:
                for loop_idx, loop in enumerate(f.loops):
                    loop[color_layer] = c0 if loop_idx in (0, 1) else c1

    f_top = bm.faces.new(rows[-1])
    f_top.material_index = mat_core
    if color_layer is not None:
        for loop in f_top.loops:
            loop[color_layer] = core_rgba

    f_bot = bm.faces.new(list(reversed(rows[0])))
    f_bot.material_index = mat_core
    if color_layer is not None:
        for loop in f_bot.loops:
            loop[color_layer] = core_rgba
