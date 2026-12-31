#!/usr/bin/env python3
"""Complete 5-step PNG -> 3D / 2D-in-3D Cartoon pipeline for examples/cucumber_vine/ref.png.

Generates:
  1. step1_lines/step1_clean_lines.png (smooth outer boundary + dark hints)
  2. step3_wireframe/cucumber_vine_wireframe.blend + wireframe_4views.png
  3. step4_stolen_uv/cucumber_vine_stolen_uv.blend + stolen_uv_comparison_sheet.png
  4. step5_cartoon/cucumber_vine_cartoon.blend + cartoon_4views.png (tiered black ink borders!)
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

DEFAULT_BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"


def extract_clean_ref_white(ref_path: Path, out_white: Path, bg_tol: int = 20) -> tuple[np.ndarray, np.ndarray]:
    arr = np.array(Image.open(ref_path).convert("RGBA"))
    alpha = arr[:, :, 3]
    if np.mean(alpha < 245) > 0.05:
        fg = alpha > 128
        a_f = (alpha.astype(np.float32) / 255.0)[..., None]
        white = np.clip(arr[:, :, :3].astype(np.float32) * a_f + 255.0 * (1.0 - a_f), 0, 255).astype(np.uint8)
    else:
        rgb_i = arr[:, :, :3].astype(np.int16)
        border = np.concatenate([rgb_i[0], rgb_i[-1], rgb_i[:, 0], rgb_i[:, -1]], axis=0)
        bg = np.median(border, axis=0)
        fg = np.linalg.norm(rgb_i - bg, axis=2) > bg_tol
        white = np.where(fg[..., None], arr[:, :, :3], 255).astype(np.uint8)
    white[~fg] = 255
    Image.fromarray(white, "RGB").save(out_white)
    return white, fg


def make_step1_lines(ref_white: np.ndarray, fg: np.ndarray, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    h, w = fg.shape
    W, H = w * 3, h * 3
    fg_hi = np.array(
        Image.fromarray((fg.astype(np.uint8) * 255), "L").resize((W, H), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(1.4))
    ) > 128
    pad = np.pad(fg_hi, 2, mode="constant")
    er = np.ones_like(fg_hi)
    dil = np.zeros_like(fg_hi)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dx * dx + dy * dy <= 5:
                sub = pad[2 + dy : 2 + dy + H, 2 + dx : 2 + dx + W]
                er &= sub
                dil |= sub
    outer = np.logical_and(dil, ~er)
    out = np.full((H, W, 3), 255, dtype=np.uint8)
    out[outer] = [14, 16, 22]
    Image.fromarray(out, "RGB").save(out_dir / "step1_clean_lines.png")


BLENDER_CUCUMBER_SCRIPT = r'''
import bpy
import bmesh
import json
import math
import sys
from mathutils import Vector, Euler
from pathlib import Path

repo_root = Path(r"{repo_root}")
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from generators.sweep_curve import build_sweep_tube
from generators.pattern_and_material import hex_to_linear_rgba, make_surface_material

ref_white_path = r"{ref_white_path}"
out_root = Path(r"{out_root}")
rw, rh = 227, 380
world_h = 2.0
world_w = world_h * (rw / float(rh))

def px_to_w(px, py, wy=0.0):
    return ((px / float(rw) - 0.5) * world_w, wy, (1.0 - py / float(rh)) * world_h)

def build_textured_world_and_lights(scene, pure_toon=False):
    scene.render.engine = 'BLENDER_EEVEE'
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.render.resolution_x = 340
    scene.render.resolution_y = 570
    scene.render.film_transparent = False
    scene.render.use_freestyle = False
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'

    if scene.world is None:
        scene.world = bpy.data.worlds.new("PureWhiteWorld")
    w = scene.world
    if w.node_tree is None:
        w.use_nodes = True
    wnt = w.node_tree
    wnt.nodes.clear()
    w_out = wnt.nodes.new("ShaderNodeOutputWorld")
    if pure_toon:
        bg = wnt.nodes.new("ShaderNodeBackground")
        bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        bg.inputs["Strength"].default_value = 0.90
        wnt.links.new(bg.outputs["Background"], w_out.inputs["Surface"])
        sun_d = bpy.data.lights.new("ToonSun", type='SUN')
        sun_d.energy = 3.0
        sun_o = bpy.data.objects.new("ToonSun", sun_d)
        scene.collection.objects.link(sun_o)
        sun_o.rotation_euler = (math.radians(52), math.radians(10), math.radians(-26))
    else:
        lp = wnt.nodes.new("ShaderNodeLightPath")
        bg_cam = wnt.nodes.new("ShaderNodeBackground")
        bg_cam.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        bg_cam.inputs["Strength"].default_value = 1.0
        bg_lit = wnt.nodes.new("ShaderNodeBackground")
        bg_lit.inputs["Color"].default_value = (1.0, 1.0, 0.98, 1.0)
        bg_lit.inputs["Strength"].default_value = 0.45
        mix_w = wnt.nodes.new("ShaderNodeMixShader")
        wnt.links.new(lp.outputs["Is Camera Ray"], mix_w.inputs["Fac"])
        wnt.links.new(bg_lit.outputs["Background"], mix_w.inputs[1])
        wnt.links.new(bg_cam.outputs["Background"], mix_w.inputs[2])
        wnt.links.new(mix_w.outputs["Shader"], w_out.inputs["Surface"])

        for name, loc, en in [("Key", (-1.4, -3.2, 2.4), 72.0), ("Fill", (2.0, -2.5, 1.4), 40.0), ("Back", (0.2, 3.4, 1.8), 38.0)]:
            d = bpy.data.lights.new(name, type='AREA')
            d.energy = en
            d.size = 2.6
            o = bpy.data.objects.new(name, d)
            scene.collection.objects.link(o)
            o.location = Vector(loc)
            o.rotation_euler = (Vector((0.0, 0.0, 1.0)) - o.location).to_track_quat('-Z', 'Y').to_euler()

def make_bumpy_cucumber(name, p_top, p_bot, radius, bump_amp=0.0045, radial_segs=32, len_segs=28, mat=None):
    v0 = Vector(p_top)
    v1 = Vector(p_bot)
    axis = v1 - v0
    length = axis.length
    z_dir = axis.normalized()
    up = Vector((0.0, 1.0, 0.0)) if abs(z_dir.y) < 0.9 else Vector((1.0, 0.0, 0.0))
    x_dir = z_dir.cross(up).normalized()
    y_dir = z_dir.cross(x_dir).normalized()

    bm = bmesh.new()
    rings = []
    for i in range(len_segs + 1):
        t = i / float(len_segs)  # 0=top, 1=bottom
        # Rounded plump cucumber silhouette profile
        prof = math.sin(math.pi * (0.04 + 0.92 * t)) ** 0.38
        # Slight organic plump bulge toward bottom
        prof *= (0.92 + 0.14 * math.sin(t * math.pi * 0.85))
        c = v0 + axis * t + x_dir * (0.010 * math.sin(t * math.pi))
        r_base = max(0.004, radius * prof)
        ring = []
        for s in range(radial_segs):
            ang = 2.0 * math.pi * s / radial_segs
            # Characteristic cucumber warts / longitudinal ridges!
            ridge = 1.0 + 0.03 * math.cos(ang * 8.0)
            bump = bump_amp * max(0.0, math.sin(ang * 13.0 + i * 2.1) * math.cos(i * 1.7 + ang * 5.0)) * prof
            rr = r_base * ridge + bump
            pt = c + (x_dir * math.cos(ang) + y_dir * math.sin(ang)) * rr
            ring.append(bm.verts.new(pt))
        rings.append(ring)

    for i in range(len_segs):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(radial_segs):
            sn = (s + 1) % radial_segs
            bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    if mat:
        obj.data.materials.append(mat)
    bpy.context.scene.collection.objects.link(obj)
    return obj

def make_palmate_leaf(name, center_xyz, rx, rz, rot_xyz_deg, cup_depth=0.045, mat=None):
    """Build a realistic cupped serrated palmate cucumber leaf with real 3D thickness."""
    bm = bmesh.new()
    segs_ang = 36
    rings_r = 6
    grid_top = []
    grid_bot = []
    thick = 0.008

    for ri in range(1, rings_r + 1):
        u = ri / float(rings_r)
        rt, rb = [], []
        for s in range(segs_ang):
            ang = 2.0 * math.pi * s / segs_ang
            # Classic 5-lobed cordate/palmate cucumber leaf silhouette + soft serrations
            lobe = 1.0 + 0.18 * math.cos(ang * 5.0 - math.pi * 0.5) + 0.07 * math.sin(ang * 3.0)
            serr = 1.0 + 0.035 * math.sin(ang * 22.0) * (u ** 1.5)
            rad_x = rx * u * lobe * serr
            rad_z = rz * u * lobe * serr
            lx = math.cos(ang) * rad_x
            lz = math.sin(ang) * rad_z
            # Gentle cup + downward tip droop
            ly = -cup_depth * (u * u) * (0.6 + 0.4 * math.sin(ang)) + 0.018 * (u ** 2.0)
            ht = thick * 0.5 * (1.0 - 0.55 * u)
            rt.append(bm.verts.new((lx, ly - ht, lz)))
            rb.append(bm.verts.new((lx, ly + ht, lz)))
        grid_top.append(rt)
        grid_bot.append(rb)

    c_top = bm.verts.new((0.0, -thick * 0.5, 0.0))
    c_bot = bm.verts.new((0.0, thick * 0.5, 0.0))
    for s in range(segs_ang):
        sn = (s + 1) % segs_ang
        bm.faces.new((c_top, grid_top[0][s], grid_top[0][sn]))
        bm.faces.new((c_bot, grid_bot[0][sn], grid_bot[0][s]))
    for ri in range(rings_r - 1):
        for s in range(segs_ang):
            sn = (s + 1) % segs_ang
            bm.faces.new((grid_top[ri][s], grid_top[ri + 1][s], grid_top[ri + 1][sn], grid_top[ri][sn]))
            bm.faces.new((grid_bot[ri][sn], grid_bot[ri + 1][sn], grid_bot[ri + 1][s], grid_bot[ri][s]))
    # Edge rim wall
    for s in range(segs_ang):
        sn = (s + 1) % segs_ang
        bm.faces.new((grid_top[-1][s], grid_bot[-1][s], grid_bot[-1][sn], grid_top[-1][sn]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    obj.location = Vector(center_xyz)
    obj.rotation_euler = tuple(math.radians(a) for a in rot_xyz_deg)
    if mat:
        obj.data.materials.append(mat)
    bpy.context.scene.collection.objects.link(obj)
    return obj

def make_geometry_set(root, mats):
    # 1. Left & right plump bumpy cucumbers
    c1 = make_bumpy_cucumber("Cucumber_Left", px_to_w(87, 94, -0.02), px_to_w(82, 207, 0.01), radius=0.098, mat=mats["cuc_dark"])
    c2 = make_bumpy_cucumber("Cucumber_Right", px_to_w(129, 68, 0.03), px_to_w(151, 173, 0.05), radius=0.100, mat=mats["cuc_dark"])
    # Dried brown blossom tips
    t1 = make_bumpy_cucumber("Tip_Left", px_to_w(83, 206, 0.01), px_to_w(84, 217, 0.01), radius=0.016, bump_amp=0.002, radial_segs=10, len_segs=6, mat=mats["brown"])
    t2 = make_bumpy_cucumber("Tip_Right", px_to_w(151, 172, 0.05), px_to_w(156, 183, 0.05), radius=0.016, bump_amp=0.002, radial_segs=10, len_segs=6, mat=mats["brown"])
    # Top baby cucumber + yellow blossom
    c_baby = make_bumpy_cucumber("Cucumber_Baby", px_to_w(115, 29, 0.0), px_to_w(91, 30, 0.0), radius=0.028, bump_amp=0.001, radial_segs=14, len_segs=10, mat=mats["stem"])
    bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.034, location=px_to_w(81, 31, 0.0))
    fl1 = bpy.context.active_object
    fl1.name = "Blossom_Left"
    fl1.scale = (1.15, 0.65, 0.72)
    fl1.data.materials.append(mats["blossom"])
    bpy.ops.mesh.primitive_uv_sphere_add(segments=10, ring_count=6, radius=0.022, location=px_to_w(145, 16, 0.0))
    fl2 = bpy.context.active_object
    fl2.name = "Blossom_Right"
    fl2.scale = (1.2, 0.65, 0.65)
    fl2.data.materials.append(mats["blossom"])

    # 2. Realistic cupped palmate cucumber leaves
    l1 = make_palmate_leaf("Leaf_BottomRight", px_to_w(138, 304, -0.05), rx=0.255, rz=0.275, rot_xyz_deg=(-14, 6, -12), cup_depth=0.050, mat=mats["leaf"])
    l2 = make_palmate_leaf("Leaf_MidLeft", px_to_w(86, 246, -0.01), rx=0.205, rz=0.185, rot_xyz_deg=(-18, -10, 18), cup_depth=0.042, mat=mats["leaf"])
    l3 = make_palmate_leaf("Leaf_CenterBack", px_to_w(122, 166, 0.08), rx=0.135, rz=0.135, rot_xyz_deg=(12, 8, -15), cup_depth=0.028, mat=mats["leaf"])
    l4 = make_palmate_leaf("Leaf_UpperLeft", px_to_w(98, 86, 0.04), rx=0.095, rz=0.082, rot_xyz_deg=(-16, -8, 12), cup_depth=0.022, mat=mats["leaf"])
    l5 = make_palmate_leaf("Leaf_Crown", px_to_w(118, 52, 0.06), rx=0.090, rz=0.072, rot_xyz_deg=(8, 6, 4), cup_depth=0.018, mat=mats["leaf"])

    # 3. Main curved vine stem + curling pale tendril
    main_stem = build_sweep_tube(
        "MainVineStem",
        [px_to_w(117, 4, 0.01), px_to_w(114, 52, 0.01), px_to_w(108, 92, 0.01), px_to_w(116, 165, 0.02), px_to_w(125, 248, 0.03)],
        radius_start=0.016, radius_end=0.011, radial_segments=10, material=mats["stem"],
    )
    tendril_pts = [
        px_to_w(107, 94, -0.02),
        px_to_w(112, 148, -0.04),
        px_to_w(125, 204, -0.06),
        px_to_w(138, 256, -0.07),
        px_to_w(144, 288, -0.08),
        px_to_w(136, 297, -0.08),
        px_to_w(131, 290, -0.07),
        px_to_w(137, 282, -0.06),
    ]
    tendril = build_sweep_tube("VineTendril", tendril_pts, radius_start=0.0085, radius_end=0.0045, radial_segments=8, material=mats["tendril"])

    objs = [c1, c2, t1, t2, c_baby, fl1, fl2, l1, l2, l3, l4, l5, main_stem, tendril]
    for o in objs:
        o.parent = root
    return objs

def setup_cam_and_render(scene, out_dir, prefix):
    cam_d = bpy.data.cameras.new("OrthoCam")
    cam_d.type = 'ORTHO'
    cam_d.sensor_fit = 'VERTICAL'
    cam_d.ortho_scale = world_h * 1.04
    cam_o = bpy.data.objects.new("OrthoCam", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o
    def aim(loc):
        cam_o.location = Vector(loc)
        cam_o.rotation_euler = (Vector((0.0, 0.0, world_h * 0.5)) - cam_o.location).to_track_quat('-Z', 'Y').to_euler()
    for ang, loc in [("000", (0.0, -4.0, 1.0)), ("045", (2.8, -2.8, 1.1)), ("090", (4.0, 0.0, 1.0)), ("180", (0.0, 4.0, 1.0))]:
        aim(loc)
        scene.render.filepath = str(out_dir / f"{prefix}_{ang}.png")
        bpy.ops.render.render(write_still=True)
    aim((0.0, -4.0, 1.0))

# ==========================================================
# BUILD 1: PURE 3D WIREFRAME (.blend)
# ==========================================================
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
build_textured_world_and_lights(sc, pure_toon=True)
root = bpy.data.objects.new("cucumber_vine_wireframe", None)
sc.collection.objects.link(root)

mat_w = bpy.data.materials.new("WireMat")
if mat_w.node_tree is None:
    mat_w.use_nodes = True
mat_w.node_tree.nodes.clear()
wo = mat_w.node_tree.nodes.new("ShaderNodeOutputMaterial")
we = mat_w.node_tree.nodes.new("ShaderNodeEmission")
we.inputs["Color"].default_value = (0.06, 0.07, 0.09, 1.0)
mat_w.node_tree.links.new(we.outputs["Emission"], wo.inputs["Surface"])
wmats = {k: mat_w for k in ["cuc_dark", "brown", "stem", "blossom", "leaf", "tendril"]}
wobjs = make_geometry_set(root, wmats)
for o in wobjs:
    mod = o.modifiers.new("Wire", type='WIREFRAME')
    mod.thickness = 0.0045
    mod.use_replace = True
d_wire = out_root / "step3_wireframe"
d_wire.mkdir(parents=True, exist_ok=True)
setup_cam_and_render(sc, d_wire, "wire")
bpy.ops.wm.save_as_mainfile(filepath=str(d_wire / "cucumber_vine_wireframe.blend"))

# ==========================================================
# BUILD 2: STOLEN-PNG UV PROJECTION (.blend)
# ==========================================================
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
build_textured_world_and_lights(sc, pure_toon=False)
root = bpy.data.objects.new("cucumber_vine_stolen_uv", None)
sc.collection.objects.link(root)
ref_img = bpy.data.images.load(ref_white_path)
ref_img.pack()

def make_uv_mat(name, fallback_hex, roughness=0.55):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = ref_img
    tex.extension = 'EXTEND'
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(tex.outputs["Color"], em.inputs["Color"])
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba(fallback_hex)
    bsdf.inputs["Roughness"].default_value = roughness
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = -0.35
    mr.inputs["From Max"].default_value = 0.05
    mr.clamp = True
    nt.links.new(sep.outputs["Y"], mr.inputs["Value"])
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(mr.outputs["Result"], mix.inputs["Fac"])
    nt.links.new(em.outputs["Emission"], mix.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return m

umats = {
    "cuc_dark": make_uv_mat("UVCuc", "#2C591A", 0.42),
    "brown": make_uv_mat("UVBrown", "#5A462C", 0.85),
    "stem": make_uv_mat("UVStem", "#76A428", 0.58),
    "blossom": make_uv_mat("UVBlossom", "#F2BE18", 0.52),
    "leaf": make_uv_mat("UVLeaf", "#7EB618", 0.52),
    "tendril": make_uv_mat("UVTendril", "#B8D072", 0.55),
}
uobjs = make_geometry_set(root, umats)
bpy.context.view_layer.update()
for o in uobjs:
    mesh = o.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    uvl = mesh.uv_layers.active.data
    mw = o.matrix_world
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            v = mw @ mesh.vertices[mesh.loops[li].vertex_index].co
            u = (v.x / world_w) + 0.5
            w_v = v.z / world_h
            uvl[li].uv = (max(0.0, min(1.0, u)), max(0.0, min(1.0, w_v)))
d_uv = out_root / "step4_stolen_uv"
d_uv.mkdir(parents=True, exist_ok=True)
setup_cam_and_render(sc, d_uv, "uv")
bpy.ops.wm.save_as_mainfile(filepath=str(d_uv / "cucumber_vine_stolen_uv.blend"))

# ==========================================================
# BUILD 3: 2D-IN-3D CARTOON WITH TIERED BLACK BORDERS (.blend)
# ==========================================================
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
build_textured_world_and_lights(sc, pure_toon=True)
root = bpy.data.objects.new("cucumber_vine_cartoon", None)
sc.collection.objects.link(root)

mat_ink = bpy.data.materials.new("ToonOutlineInk")
if mat_ink.node_tree is None:
    mat_ink.use_nodes = True
mat_ink.use_backface_culling = True
mat_ink.node_tree.nodes.clear()
io = mat_ink.node_tree.nodes.new("ShaderNodeOutputMaterial")
ie = mat_ink.node_tree.nodes.new("ShaderNodeEmission")
ie.inputs["Color"].default_value = (0.02, 0.02, 0.03, 1.0)
mat_ink.node_tree.links.new(ie.outputs["Emission"], io.inputs["Surface"])

def make_toon_mat(name, base_hex, sh=0.72, th=0.36):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
    diff.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    s2r = nt.nodes.new("ShaderNodeShaderToRGB")
    rmp = nt.nodes.new("ShaderNodeValToRGB")
    rmp.color_ramp.interpolation = 'CONSTANT'
    b = hex_to_linear_rgba(base_hex)
    rmp.color_ramp.elements[0].position = 0.0
    rmp.color_ramp.elements[0].color = (b[0]*sh, b[1]*sh, b[2]*sh, 1.0)
    rmp.color_ramp.elements[1].position = th
    rmp.color_ramp.elements[1].color = b
    nt.links.new(diff.outputs["BSDF"], s2r.inputs["Shader"])
    nt.links.new(s2r.outputs["Color"], rmp.inputs["Fac"])
    nt.links.new(rmp.outputs["Color"], out.inputs["Surface"])
    return m

cmats = {
    "cuc_dark": make_toon_mat("ToonCuc", "#2E601B", 0.68, 0.35),
    "brown": make_toon_mat("ToonBrown", "#5A462C", 0.72, 0.42),
    "stem": make_toon_mat("ToonStem", "#82B428", 0.74, 0.36),
    "blossom": make_toon_mat("ToonBlossom", "#F7CA18", 0.76, 0.35),
    "leaf": make_toon_mat("ToonLeaf", "#89C41A", 0.74, 0.35),
    "tendril": make_toon_mat("ToonTendril", "#C8E082", 0.78, 0.35),
}
cobjs = make_geometry_set(root, cmats)
for o in cobjs:
    o.data.materials.append(mat_ink)
    mod = o.modifiers.new("CartoonOutline", type='SOLIDIFY')
    # Importance-scaled black border thickness!
    if "Cucumber_Left" in o.name or "Cucumber_Right" in o.name:
        mod.thickness = -0.011
    elif "Leaf_" in o.name:
        mod.thickness = -0.0065
    else:
        mod.thickness = -0.0038
    mod.offset = 1.0
    mod.use_flip_normals = True
    mod.material_offset = 1
    mod.use_quality_normals = True

d_toon = out_root / "step5_cartoon"
d_toon.mkdir(parents=True, exist_ok=True)
setup_cam_and_render(sc, d_toon, "toon")
bpy.ops.wm.save_as_mainfile(filepath=str(d_toon / "cucumber_vine_cartoon.blend"))

print("CUCUMBER_PIPELINE_DONE")
'''


def stitch_sheet(entries: list[tuple[str, Path]], out_p: Path) -> None:
    tw, th = 280, 480
    sheet = Image.new("RGB", (tw * len(entries), th), (255, 255, 255))
    sd = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for i, (label, path) in enumerate(entries):
        im = Image.open(path).convert("RGB")
        sc = min((tw - 14) / im.width, (th - 44) / im.height)
        nw, nh = max(1, int(im.width * sc)), max(1, int(im.height * sc))
        res = im.resize((nw, nh), Image.Resampling.LANCZOS)
        sheet.paste(res, (i * tw + (tw - nw) // 2, 32 + (th - 40 - nh) // 2))
        sd.rectangle([i * tw, 0, (i + 1) * tw, 28], fill=(22, 26, 32))
        sd.text((i * tw + 8, 8), label, fill=(246, 248, 252), font=font)
    sheet.save(out_p)


def main() -> None:
    out_root = Path(r"d:\fb videos\3d-python-script-from-images\examples\cucumber_vine")
    ref_p = out_root / "ref.png"
    ref_white_p = out_root / "ref_white.png"
    ref_white, fg = extract_clean_ref_white(ref_p, ref_white_p)
    make_step1_lines(ref_white, fg, out_root / "step1_lines")

    repo_root = Path(__file__).resolve().parents[2]
    code = (
        BLENDER_CUCUMBER_SCRIPT
        .replace("{repo_root}", str(repo_root))
        .replace("{ref_white_path}", str(ref_white_p.resolve()))
        .replace("{out_root}", str(out_root.resolve()))
    )
    with tempfile.NamedTemporaryFile("w", suffix="_cuc.py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        tmp_p = Path(tmp.name)
    try:
        subprocess.run([DEFAULT_BLENDER, "--background", "--python", str(tmp_p)], check=True)
    finally:
        tmp_p.unlink(missing_ok=True)

    # Master 6-panel proof sheet comparing Original -> Wireframe -> Stolen UV -> Cartoon 0/45/90!
    stitch_sheet(
        [
            ("1. ORIGINAL PNG", ref_white_p),
            ("2. 3D WIREFRAME", out_root / "step3_wireframe" / "wire_000.png"),
            ("3. STOLEN UV 000°", out_root / "step4_stolen_uv" / "uv_000.png"),
            ("4. CARTOON 000°", out_root / "step5_cartoon" / "toon_000.png"),
            ("5. CARTOON 045°", out_root / "step5_cartoon" / "toon_045.png"),
            ("6. CARTOON 090°", out_root / "step5_cartoon" / "toon_090.png"),
        ],
        out_root / "cucumber_vine_master_proof.png",
    )
    print("ALL CUCUMBER VINE OUTPUTS SAVED!")


if __name__ == "__main__":
    main()
