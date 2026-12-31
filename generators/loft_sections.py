"""Universal cross-section loft generator (`loft_sections`).

Stacks arbitrary closed 2D cross-section rings into a smooth, manifold 3D body.
"""

from __future__ import annotations

import math


def make_ellipse_ring(
    center: tuple[float, float, float],
    rx: float,
    ry: float,
    segments: int = 32,
) -> list[tuple[float, float, float]]:
    cx, cy, cz = center
    return [
        (
            cx + math.cos(2.0 * math.pi * i / segments) * rx,
            cy + math.sin(2.0 * math.pi * i / segments) * ry,
            cz,
        )
        for i in range(segments)
    ]


def build_loft_mesh(
    name: str,
    sections: list[list[tuple[float, float, float]]],
    cap_ends: bool = True,
    material=None,
    collection=None,
):
    """Build a lofted 3D mesh from a list of equal-length 3D vertex rings."""
    import bpy
    import bmesh

    if len(sections) < 2:
        raise ValueError("sections must contain at least 2 rings.")
    n = len(sections[0])
    if any(len(sec) != n for sec in sections):
        raise ValueError("All loft sections must have the same vertex count.")

    bm = bmesh.new()
    rings = [[bm.verts.new(pt) for pt in sec] for sec in sections]
    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(n):
            sn = (s + 1) % n
            bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))

    if cap_ends:
        bm.faces.new(list(reversed(rings[0])))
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
