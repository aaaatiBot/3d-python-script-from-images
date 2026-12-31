"""Mode A: Parametric procedural prop generator (starter example: volumetric bamboo bundle).

When executed directly inside Blender, builds a clean, beveled, node-segmented
bamboo bundle with rope lashings and saves the scene for validation.
"""

from __future__ import annotations

import math

# ---- Named Constants (edit these for repair iterations) ----
ASSET_NAME = "starter_bamboo_bundle"
STALK_COUNT = 3
STALK_HEIGHT = 1.8
STALK_RADIUS = 0.085
NODE_COUNT = 5
NODE_BULGE = 1.18
NODE_BAND_HALF = 0.032
RADIAL_SEGMENTS = 28
BUNDLE_SPREAD = 0.10
ROPE_Z_RATIOS = (0.28, 0.72)
ROPE_MAJOR_OFFSET = 0.015
ROPE_MINOR_RADIUS = 0.022

COLOR_BAMBOO_DARK = (0.20, 0.42, 0.16, 1.0)
COLOR_BAMBOO_LIGHT = (0.31, 0.56, 0.20, 1.0)
COLOR_BAMBOO_NODE = (0.46, 0.58, 0.26, 1.0)
COLOR_ROPE = (0.58, 0.42, 0.24, 1.0)


def make_material(name: str, rgba: tuple[float, float, float, float], roughness: float = 0.55):
    import bpy

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = roughness
    return mat


def create_segmented_stalk(name: str, height: float, radius: float, node_count: int, mat_body, mat_node):
    import bpy
    import bmesh

    bm = bmesh.new()
    rings = []

    z_samples = [0.0]
    for i in range(1, node_count):
        nz = height * (i / node_count)
        z_samples.extend([nz - NODE_BAND_HALF * 1.4, nz - NODE_BAND_HALF * 0.4, nz, nz + NODE_BAND_HALF * 0.4, nz + NODE_BAND_HALF * 1.4])
    z_samples.append(height)

    for z in z_samples:
        r = radius * (1.0 - 0.10 * (z / height))
        for i in range(1, node_count):
            nz = height * (i / node_count)
            d = abs(z - nz)
            if d < NODE_BAND_HALF * 0.5:
                r *= NODE_BULGE
                break
            if d < NODE_BAND_HALF:
                r *= 1.0 + (NODE_BULGE - 1.0) * 0.55
                break

        ring = []
        for s in range(RADIAL_SEGMENTS):
            ang = 2.0 * math.pi * s / RADIAL_SEGMENTS
            ring.append(bm.verts.new((math.cos(ang) * r, math.sin(ang) * r, z)))
        rings.append((z, ring))

    for idx in range(len(rings) - 1):
        z0, r0 = rings[idx]
        z1, r1 = rings[idx + 1]
        z_mid = 0.5 * (z0 + z1)
        is_node_band = any(abs(z_mid - height * (i / node_count)) < NODE_BAND_HALF for i in range(1, node_count))
        mat_idx = 1 if is_node_band else 0
        for s in range(RADIAL_SEGMENTS):
            sn = (s + 1) % RADIAL_SEGMENTS
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = mat_idx

    # Cap top and bottom with slight inset look (manifold)
    bm.faces.new(list(reversed(rings[0][1]))).material_index = 1
    bm.faces.new(rings[-1][1]).material_index = 1
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    for poly in mesh.polygons:
        poly.use_smooth = True

    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat_body)
    obj.data.materials.append(mat_node)
    return obj


def create_rope_band(name: str, z: float, major_radius: float, minor_radius: float, mat_rope):
    import bpy

    bpy.ops.mesh.primitive_torus_add(
        align="WORLD",
        location=(0.0, 0.0, z),
        major_radius=major_radius,
        minor_radius=minor_radius,
        major_segments=40,
        minor_segments=14,
    )
    torus = bpy.context.active_object
    torus.name = name
    for poly in torus.data.polygons:
        poly.use_smooth = True
    torus.data.materials.append(mat_rope)
    return torus


def build_starter_bamboo_bundle():
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.view_settings.view_transform = "Standard"

    root = bpy.data.objects.new(ASSET_NAME, None)
    scene.collection.objects.link(root)

    mat_a = make_material("Bamboo_Body_Dark", COLOR_BAMBOO_DARK, roughness=0.42)
    mat_b = make_material("Bamboo_Body_Light", COLOR_BAMBOO_LIGHT, roughness=0.38)
    mat_node = make_material("Bamboo_Node_Ring", COLOR_BAMBOO_NODE, roughness=0.58)
    mat_rope = make_material("Bundle_Rope", COLOR_ROPE, roughness=0.82)

    for i in range(STALK_COUNT):
        ang = 2.0 * math.pi * i / STALK_COUNT + math.pi / 6.0
        ox = math.cos(ang) * BUNDLE_SPREAD
        oy = math.sin(ang) * BUNDLE_SPREAD
        height = STALK_HEIGHT * (1.0 - 0.05 * (i % 2))
        mat = mat_a if i % 2 == 0 else mat_b
        stalk = create_segmented_stalk(f"BambooStalk_{i+1}", height, STALK_RADIUS, NODE_COUNT, mat, mat_node)
        scene.collection.objects.link(stalk)
        stalk.location = (ox, oy, 0.0)
        stalk.rotation_euler = (math.radians(-1.8 * math.sin(ang)), math.radians(1.8 * math.cos(ang)), 0.0)
        stalk.parent = root

    band_radius = BUNDLE_SPREAD + STALK_RADIUS + ROPE_MAJOR_OFFSET
    for idx, ratio in enumerate(ROPE_Z_RATIOS):
        rope = create_rope_band(f"RopeBand_{idx+1}", STALK_HEIGHT * ratio, band_radius, ROPE_MINOR_RADIUS, mat_rope)
        rope.parent = root

    return root


if __name__ == "__main__":
    build_starter_bamboo_bundle()
