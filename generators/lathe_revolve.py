"""Universal rotational/lathe 3D mesh generator (`lathe_revolve`).

Revolves a smooth outer (and optional inner cavity) r(z) profile into a manifold,
cleanly shaded volumetric Blender mesh with zero flat-plane hacks.
"""

from __future__ import annotations

import math


def _smooth_profile(points: list[tuple[float, float]], subdivisions: int = 2) -> list[tuple[float, float]]:
    """Catmull-Rom subdivide a 2D (z, r) profile for smooth curvature."""
    if len(points) < 3 or subdivisions <= 0:
        return list(points)
    out: list[tuple[float, float]] = []
    pts = [points[0]] + list(points) + [points[-1]]
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for s in range(subdivisions):
            t = s / float(subdivisions)
            t2 = t * t
            t3 = t2 * t
            z = 0.5 * (
                (2.0 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
            )
            r = 0.5 * (
                (2.0 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
            )
            out.append((z, max(0.0, r)))
    out.append(points[-1])
    return out


def build_lathe_mesh(
    name: str,
    profile_zr: list[tuple[float, float]],
    radial_segments: int = 48,
    smooth_subdivisions: int = 2,
    wall_thickness: float = 0.0,
    cavity_depth_ratio: float = 0.72,
    material=None,
    collection=None,
):
    """Build a revolved 3D mesh from [(z, radius), ...] bottom-to-top profile points.

    If wall_thickness > 0, closes the rim downward into an inner hollow cavity.
    """
    import bpy
    import bmesh

    outer = _smooth_profile(profile_zr, subdivisions=smooth_subdivisions)
    if len(outer) < 2:
        raise ValueError("profile_zr must contain at least 2 (z, r) points.")

    loop: list[tuple[float, float]] = list(outer)
    if wall_thickness > 0.0:
        z_min = outer[0][0]
        z_max = outer[-1][0]
        cavity_floor_z = z_max - (z_max - z_min) * cavity_depth_ratio
        inner_pts = []
        for z, r in reversed(outer):
            if z < cavity_floor_z:
                break
            inner_r = max(0.008, r - wall_thickness)
            inner_pts.append((z - wall_thickness * 0.15 if z == z_max else z, inner_r))
        if inner_pts:
            loop.extend(inner_pts)
            # Close inner bottom disc
            loop.append((inner_pts[-1][0], 0.002))

    bm = bmesh.new()
    rings = []
    for z, r in loop:
        r_safe = max(0.001, r)
        ring = []
        for s in range(radial_segments):
            ang = 2.0 * math.pi * s / radial_segments
            ring.append(bm.verts.new((math.cos(ang) * r_safe, math.sin(ang) * r_safe, z)))
        rings.append(ring)

    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(radial_segments):
            sn = (s + 1) % radial_segments
            bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))

    # Cap bottom
    bm.faces.new(list(reversed(rings[0])))
    if wall_thickness > 0.0:
        # Cap inner cavity floor
        bm.faces.new(rings[-1])
    else:
        bm.faces.new(rings[-1])

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for poly in mesh.polygons:
        poly.use_smooth = True

    obj = bpy.data.objects.new(name, mesh)
    if material is not None:
        obj.data.materials.append(material)
    target_coll = collection if collection is not None else bpy.context.scene.collection
    target_coll.objects.link(obj)
    return obj
