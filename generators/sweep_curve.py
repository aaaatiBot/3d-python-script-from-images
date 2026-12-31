"""Universal tubular sweep generator (`sweep_curve`).

Sweeps a smooth circular/elliptical 2D profile along a fitted 3D spline centerline
(stems, pipes, handles, limbs, tails, cables, branches).
"""

from __future__ import annotations

import math


def _sample_spline(points: list[tuple[float, float, float]], samples_per_seg: int = 8) -> list[tuple[float, float, float]]:
    if len(points) < 2:
        return list(points)
    if len(points) == 2:
        p0, p1 = points
        return [
            (
                p0[0] + (p1[0] - p0[0]) * (i / samples_per_seg),
                p0[1] + (p1[1] - p0[1]) * (i / samples_per_seg),
                p0[2] + (p1[2] - p0[2]) * (i / samples_per_seg),
            )
            for i in range(samples_per_seg + 1)
        ]
    pts = [points[0]] + list(points) + [points[-1]]
    out: list[tuple[float, float, float]] = []
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for s in range(samples_per_seg):
            t = s / float(samples_per_seg)
            t2, t3 = t * t, t * t * t
            coord = []
            for k in range(3):
                coord.append(
                    0.5
                    * (
                        (2.0 * p1[k])
                        + (-p0[k] + p2[k]) * t
                        + (2.0 * p0[k] - 5.0 * p1[k] + 4.0 * p2[k] - p3[k]) * t2
                        + (-p0[k] + 3.0 * p1[k] - 3.0 * p2[k] + p3[k]) * t3
                    )
                )
            out.append((coord[0], coord[1], coord[2]))
    out.append(points[-1])
    return out


def build_sweep_tube(
    name: str,
    control_points: list[tuple[float, float, float]],
    radius_start: float = 0.015,
    radius_end: float = 0.012,
    radial_segments: int = 12,
    samples_per_seg: int = 6,
    material=None,
    collection=None,
):
    """Build a tapered volumetric tube along a smooth 3D spline."""
    import bpy
    import bmesh
    from mathutils import Vector

    path = [Vector(p) for p in _sample_spline(control_points, samples_per_seg=samples_per_seg)]
    bm = bmesh.new()
    rings = []

    for idx, pt in enumerate(path):
        t = idx / max(1, len(path) - 1)
        r = radius_start * (1.0 - t) + radius_end * t
        if idx == 0:
            tangent = (path[1] - path[0]).normalized()
        elif idx == len(path) - 1:
            tangent = (path[-1] - path[-2]).normalized()
        else:
            tangent = (path[idx + 1] - path[idx - 1]).normalized()
        if tangent.length < 1e-6:
            tangent = Vector((0.0, 0.0, 1.0))

        up = Vector((0.0, 1.0, 0.0)) if abs(tangent.y) < 0.9 else Vector((1.0, 0.0, 0.0))
        normal = tangent.cross(up).normalized()
        binormal = tangent.cross(normal).normalized()

        ring = []
        for s in range(radial_segments):
            ang = 2.0 * math.pi * s / radial_segments
            offset = (normal * math.cos(ang) + binormal * math.sin(ang)) * r
            ring.append(bm.verts.new(pt + offset))
        rings.append(ring)

    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(radial_segments):
            sn = (s + 1) % radial_segments
            bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))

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
