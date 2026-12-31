#!/usr/bin/env python3
"""Complete 6-step PNG -> 2D-in-3D Cartoon Blender pipeline for examples/pumpkin_vine/ref.png.

Applies every rule from PIPELINE_GUIDE.md:
  - Step 1: Clean outer boundary trace saved to step1_clean_lines.png
  - Step 3/4/5: Sculpted 3D ribbed pumpkin, woody curved stem + star calyx, 3 ruffled
                palmate leaves, 2 open peach blossoms + 1 hanging bud blossom, vine + coiled tendril
  - Step 6: Object-aware texture overlays & translucency-driven rendering:
      * Pumpkin + stem: OPAQUE solid (0% translucency), harsh 3-tone cel shadow, bold outer
        black border (0.015), thin black rib-groove ink curves
      * Leaves: TRANSLUCENT (Subsurface=0.55, backlit glow), crisp black-ink radiating vein mesh
      * Blossoms: soft translucent peach-orange gradient star petals + thin black ink borders
"""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

DEFAULT_BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"


def make_step1_lines(ref_p: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    arr = np.array(Image.open(ref_p).convert("RGB"))
    fg = np.linalg.norm(255.0 - arr.astype(np.float32), axis=2) > 22.0
    h, w = fg.shape
    W, H = w * 2, h * 2
    fg_hi = np.array(
        Image.fromarray((fg.astype(np.uint8) * 255), "L").resize((W, H), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(1.2))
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
    p = out_dir / "step1_clean_lines.png"
    Image.fromarray(out, "RGB").save(p)
    return p


BLENDER_PUMPKIN_SCRIPT = r'''
import bpy
import bmesh
import math
import sys
from mathutils import Vector, Euler
from pathlib import Path

repo_root = Path(r"{repo_root}")
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from generators.sweep_curve import build_sweep_tube

out_dir = Path(r"{out_dir}")
blend_out = Path(r"{blend_out}")
rw, rh = 381, 347
world_h = 2.0
world_w = world_h * (rw / float(rh))

def px_to_w(px, py, wy=0.0):
    return ((px / float(rw) - 0.5) * world_w, wy, (1.0 - py / float(rh)) * world_h)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.view_settings.view_transform = 'Standard'
scene.view_settings.look = 'None'
scene.view_settings.exposure = 0.0
scene.view_settings.gamma = 1.0
scene.render.resolution_x = 520
scene.render.resolution_y = 474
scene.render.film_transparent = False
scene.render.use_freestyle = False
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGB'

if scene.world is None:
    scene.world = bpy.data.worlds.new("PureWhiteWorld")
w = scene.world
if w.node_tree is None:
    w.use_nodes = True
bg = w.node_tree.nodes.get("Background")
bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
bg.inputs["Strength"].default_value = 0.88

sun_d = bpy.data.lights.new("KeySun", type='SUN')
sun_d.energy = 3.2
sun_d.angle = math.radians(1.5)
sun_o = bpy.data.objects.new("KeySun", sun_d)
scene.collection.objects.link(sun_o)
sun_o.rotation_euler = (math.radians(52), math.radians(14), math.radians(-26))

rim_d = bpy.data.lights.new("LeafBacklight", type='AREA')
rim_d.energy = 45.0
rim_d.size = 2.8
rim_o = bpy.data.objects.new("LeafBacklight", rim_d)
scene.collection.objects.link(rim_o)
rim_o.location = Vector((0.3, 2.4, 1.1))
rim_o.rotation_euler = (Vector((0.0, 0.0, 0.9)) - rim_o.location).to_track_quat('-Z', 'Y').to_euler()

def hex_to_lin(h):
    h = h.lstrip("#")
    r, g, b = int(h[0:2], 16)/255.0, int(h[2:4], 16)/255.0, int(h[4:6], 16)/255.0
    tl = lambda c: ((c+0.055)/1.055)**2.4 if c > 0.04045 else c/12.92
    return (tl(r), tl(g), tl(b), 1.0)

def make_3tone_toon(name, shadow_hex, mid_hex, hi_hex):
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
    e0 = rmp.color_ramp.elements[0]
    e0.position = 0.0
    e0.color = hex_to_lin(shadow_hex)
    e1 = rmp.color_ramp.elements[1]
    e1.position = 0.28
    e1.color = hex_to_lin(mid_hex)
    e2 = rmp.color_ramp.elements.new(0.66)
    e2.color = hex_to_lin(hi_hex)
    nt.links.new(diff.outputs["BSDF"], s2r.inputs["Shader"])
    nt.links.new(s2r.outputs["Color"], rmp.inputs["Fac"])
    nt.links.new(rmp.outputs["Color"], out.inputs["Surface"])
    return m

def make_translucent_leaf_mat(name, base_hex, glow_hex):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_lin(base_hex)
    bsdf.inputs["Roughness"].default_value = 0.56
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.54
    transl = nt.nodes.new("ShaderNodeBsdfTranslucent")
    transl.inputs["Color"].default_value = hex_to_lin(glow_hex)
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = 0.26
    nt.links.new(bsdf.outputs["BSDF"], mix.inputs[1])
    nt.links.new(transl.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return m

def make_blossom_mat(name, inner_hex, outer_hex):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    grad = nt.nodes.new("ShaderNodeTexGradient")
    grad.gradient_type = 'SPHERICAL'
    rmp = nt.nodes.new("ShaderNodeValToRGB")
    rmp.color_ramp.elements[0].position = 0.0
    rmp.color_ramp.elements[0].color = hex_to_lin(outer_hex)
    rmp.color_ramp.elements[1].position = 0.72
    rmp.color_ramp.elements[1].color = hex_to_lin(inner_hex)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.50
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.35
    nt.links.new(tc.outputs["Object"], grad.inputs["Vector"])
    nt.links.new(grad.outputs["Fac"], rmp.inputs["Fac"])
    nt.links.new(rmp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m

mat_ink = bpy.data.materials.new("ToonOutlineInk")
if mat_ink.node_tree is None:
    mat_ink.use_nodes = True
mat_ink.use_backface_culling = True
mat_ink.node_tree.nodes.clear()
io = mat_ink.node_tree.nodes.new("ShaderNodeOutputMaterial")
ie = mat_ink.node_tree.nodes.new("ShaderNodeEmission")
ie.inputs["Color"].default_value = (0.02, 0.02, 0.03, 1.0)
mat_ink.node_tree.links.new(ie.outputs["Emission"], io.inputs["Surface"])

mat_line = bpy.data.materials.new("InnerInkLine")
if mat_line.node_tree is None:
    mat_line.use_nodes = True
mat_line.node_tree.nodes.clear()
lo = mat_line.node_tree.nodes.new("ShaderNodeOutputMaterial")
le = mat_line.node_tree.nodes.new("ShaderNodeEmission")
le.inputs["Color"].default_value = (0.08, 0.04, 0.02, 1.0)
mat_line.node_tree.links.new(le.outputs["Emission"], lo.inputs["Surface"])

def add_toon_outline(obj, thickness):
    obj.data.materials.append(mat_ink)
    mod = obj.modifiers.new("CartoonOutline", type='SOLIDIFY')
    mod.thickness = -float(thickness)
    mod.offset = 1.0
    mod.use_flip_normals = True
    mod.material_offset = len(obj.data.materials) - 1
    mod.use_quality_normals = True

def add_ink_curve(name, pts, bevel=0.0032, mat=mat_line, parent=None):
    cd = bpy.data.curves.new(name=name, type='CURVE')
    cd.dimensions = '3D'
    cd.bevel_depth = bevel
    cd.bevel_resolution = 1
    sp = cd.splines.new('POLY')
    sp.points.add(len(pts) - 1)
    for i, (x, y, z) in enumerate(pts):
        sp.points[i].co = (x, y, z, 1.0)
    obj = bpy.data.objects.new(name, cd)
    obj.data.materials.append(mat)
    scene.collection.objects.link(obj)
    if parent:
        obj.parent = parent
    return obj

root = bpy.data.objects.new("pumpkin_vine_final", None)
scene.collection.objects.link(root)

# 1. HERO RIBBED 3D PUMPKIN (OPAQUE SOLID, 3-tone crisp cel shadow, 9 sculpted lobes + rib groove ink!)
mat_pump = make_3tone_toon("ToonPumpkin", "#9E2204", "#E66A04", "#FBA012")
mat_stem = make_3tone_toon("ToonStem", "#2E4A10", "#4F7A1C", "#78A42E")
mat_leaf = make_translucent_leaf_mat("ToonPumpkinLeaf", "#4E8218", "#9BD044")
mat_blossom = make_blossom_mat("ToonPumpkinBlossom", "#F2A018", "#F49474")
mat_bud = make_3tone_toon("ToonGreenBud", "#2E5410", "#568A1E", "#7CB430")
mat_vine = make_3tone_toon("ToonVine", "#365614", "#588620", "#76A832")

p_center = Vector(px_to_w(212, 168, 0.0))
n_ribs = 9
rx_p, ry_p, rz_p = 0.615, 0.565, 0.425
seg_u, seg_v = 72, 28

bm = bmesh.new()
rows = []
for iv in range(seg_v + 1):
    phi = -math.pi * 0.5 + math.pi * (iv / float(seg_v))  # -90°..+90°
    cp, sp = math.cos(phi), math.sin(phi)
    # Top & bottom characteristic pumpkin indentation
    indent = 0.14 * (abs(sp) ** 3.2)
    z_val = rz_p * sp * (1.0 - indent)
    row = []
    for iu in range(seg_u):
        th = 2.0 * math.pi * iu / seg_u
        # Deep sculpted cartoon pumpkin lobes!
        rib = 0.85 + 0.16 * (abs(math.sin(th * n_ribs * 0.5)) ** 0.55)
        x_val = rx_p * cp * rib * math.cos(th)
        y_val = ry_p * cp * rib * math.sin(th)
        row.append(bm.verts.new(p_center + Vector((x_val, y_val, z_val))))
    rows.append(row)

for iv in range(seg_v):
    for iu in range(seg_u):
        inext = (iu + 1) % seg_u
        bm.faces.new((rows[iv][iu], rows[iv][inext], rows[iv+1][inext], rows[iv+1][iu]))
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
pm = bpy.data.meshes.new("HeroPumpkin3D")
bm.to_mesh(pm)
bm.free()
for p in pm.polygons:
    p.use_smooth = True
p_obj = bpy.data.objects.new("HeroPumpkin3D", pm)
p_obj.data.materials.append(mat_pump)
p_obj.rotation_euler = (math.radians(8.0), math.radians(-4.0), math.radians(10.0))
scene.collection.objects.link(p_obj)
add_toon_outline(p_obj, 0.015)
p_obj.parent = root

# Thin black ink groove curves sitting inside EVERY recessed pumpkin rib seam!
for r_i in range(n_ribs):
    th = 2.0 * math.pi * r_i / n_ribs
    pts = []
    for iv in range(2, seg_v - 1):
        phi = -math.pi * 0.5 + math.pi * (iv / float(seg_v))
        cp, sp = math.cos(phi), math.sin(phi)
        indent = 0.14 * (abs(sp) ** 3.2)
        rib = 0.855
        pts.append(tuple(p_center + Vector((rx_p * cp * rib * math.cos(th), ry_p * cp * rib * math.sin(th), rz_p * sp * (1.0 - indent)))))
    add_ink_curve(f"PumpkinRibLine_{r_i}", pts, bevel=0.0038, mat=mat_line, parent=p_obj)

# 2. CURVED GREEN WOODY STEM + STAR CALYX (7 sepals!)
stem_pts = [
    px_to_w(212, 108, 0.0),
    px_to_w(206, 82, 0.02),
    px_to_w(198, 60, 0.03),
    px_to_w(188, 52, 0.04),
]
p_stem = build_sweep_tube("PumpkinWoodyStem", stem_pts, radius_start=0.062, radius_end=0.038, radial_segments=10, material=mat_stem)
add_toon_outline(p_stem, 0.008)
p_stem.parent = root

# Star-shaped green calyx sepals hugging top crown
crown = Vector(px_to_w(212, 104, 0.0))
for k in range(7):
    a = 2.0 * math.pi * k / 7.0
    tip = crown + Vector((math.cos(a) * 0.21, math.sin(a) * 0.19, -0.025))
    mid = crown + Vector((math.cos(a) * 0.11, math.sin(a) * 0.10, 0.015))
    sep = build_sweep_tube(f"CalyxSepal_{k}", [tuple(crown), tuple(mid), tuple(tip)], radius_start=0.026, radius_end=0.007, radial_segments=6, material=mat_stem)
    add_toon_outline(sep, 0.0045)
    sep.parent = root

# 3. 3 LARGE RUFFLED PALMATE TRANSLUCENT LEAVES + BLACK-INK RADIATING VEINS
def make_pumpkin_leaf(name, center_px, rx, rz, rot_deg, wy=0.14):
    cx, cy, cz = px_to_w(center_px[0], center_px[1], wy)
    n = 36
    bm_l = bmesh.new()
    rings_f, rings_b = [], []
    cup_d = 0.06
    for u in (0.38, 0.72, 1.0):
        rf, rb = [], []
        for s in range(n):
            a = 2.0 * math.pi * s / n
            lobe = 1.0 + 0.22 * math.cos(a * 5.0 - 0.5) + 0.07 * math.sin(a * 11.0)
            px = math.cos(a) * rx * u * lobe
            pz = math.sin(a) * rz * u * lobe
            py = -cup_d * (u * u)
            ht = 0.009 * (1.0 - 0.45 * u)
            rf.append(bm_l.verts.new((px, py - ht, pz)))
            rb.append(bm_l.verts.new((px, py + ht, pz)))
        rings_f.append(rf)
        rings_b.append(rb)
    cf = bm_l.verts.new((0.0, -0.009, 0.0))
    cb = bm_l.verts.new((0.0, 0.009, 0.0))
    for s in range(n):
        sn = (s + 1) % n
        bm_l.faces.new((cf, rings_f[0][s], rings_f[0][sn]))
        bm_l.faces.new((cb, rings_b[0][sn], rings_b[0][s]))
    for ri in range(2):
        for s in range(n):
            sn = (s + 1) % n
            bm_l.faces.new((rings_f[ri][s], rings_f[ri+1][s], rings_f[ri+1][sn], rings_f[ri][sn]))
            bm_l.faces.new((rings_b[ri][sn], rings_b[ri+1][sn], rings_b[ri+1][s], rings_b[ri][s]))
    for s in range(n):
        sn = (s + 1) % n
        bm_l.faces.new((rings_f[-1][s], rings_b[-1][s], rings_b[-1][sn], rings_f[-1][sn]))
    bmesh.ops.recalc_face_normals(bm_l, faces=bm_l.faces)
    lm = bpy.data.meshes.new(name)
    bm_l.to_mesh(lm)
    bm_l.free()
    for p in lm.polygons:
        p.use_smooth = True
    lo = bpy.data.objects.new(name, lm)
    lo.location = Vector((cx, cy, cz))
    lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    lo.data.materials.append(mat_leaf)
    scene.collection.objects.link(lo)
    add_toon_outline(lo, 0.0085)

    # Crisp black-ink radiating vein overlay on front of each leaf
    for k in range(5):
        a = 2.0 * math.pi * k / 5.0 + 0.25
        vpts = []
        for s in range(5):
            u = 0.80 * (s / 4.0)
            vpts.append((math.cos(a) * rx * u, -cup_d * (u * u) - 0.012, math.sin(a) * rz * u))
        add_ink_curve(f"{name}_Vein_{k}", vpts, bevel=0.0032, mat=mat_line, parent=lo)
    return lo

l_top = make_pumpkin_leaf("Leaf_TopLeft", (144, 98), 0.30, 0.26, (-12, -16, 22), wy=0.28)
l_bot = make_pumpkin_leaf("Leaf_BottomLeft", (58, 232), 0.28, 0.26, (-14, -18, 12), wy=0.14)
l_right = make_pumpkin_leaf("Leaf_Right", (308, 198), 0.33, 0.36, (-10, 18, -18), wy=0.24)
for lf in (l_top, l_bot, l_right):
    lf.parent = root

# 4. 2 OPEN PEACH STAR BLOSSOMS + 1 HANGING GREEN BUD WITH TRUMPET BLOSSOM
def make_star_blossom(name, center_px, wy, sc, rot_deg):
    parent = bpy.data.objects.new(name, None)
    parent.location = Vector(px_to_w(center_px[0], center_px[1], wy))
    parent.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    scene.collection.objects.link(parent)
    for k in range(5):
        a = 2.0 * math.pi * k / 5.0
        px = math.cos(a) * sc * 0.92
        pz = math.sin(a) * sc * 0.92
        bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=6, radius=sc * 0.78, location=(px, 0.0, pz))
        pet = bpy.context.active_object
        pet.name = f"{name}_Pet_{k}"
        pet.scale = (1.35, 0.28, 0.58)
        pet.rotation_euler = (0.0, -a, 0.0)
        pet.data.materials.append(mat_blossom)
        add_toon_outline(pet, 0.0042)
        pet.parent = parent
    bpy.ops.mesh.primitive_uv_sphere_add(segments=10, ring_count=6, radius=sc * 0.36, location=(0.0, -0.015, 0.0))
    cen = bpy.context.active_object
    cen.data.materials.append(mat_pump)
    add_toon_outline(cen, 0.003)
    cen.parent = parent
    return parent

b1 = make_star_blossom("Blossom_UpperLeft", (76, 126), -0.04, 0.115, (-12, -10, 14))
b2 = make_star_blossom("Blossom_LowerLeft", (58, 224), -0.08, 0.125, (-10, -12, -8))
b1.parent = root
b2.parent = root

# Hanging green bud bulb + peach blossom tip (bottom right)
bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=12, radius=0.095, location=px_to_w(252, 290, -0.02))
bud = bpy.context.active_object
bud.name = "HangingGreenBud"
bud.scale = (1.05, 0.92, 0.88)
for p in bud.data.polygons:
    p.use_smooth = True
bud.data.materials.append(mat_bud)
add_toon_outline(bud, 0.0065)
bud.parent = root

bpy.ops.mesh.primitive_cone_add(vertices=12, radius1=0.072, radius2=0.032, depth=0.14, location=px_to_w(260, 316, -0.02))
cone = bpy.context.active_object
cone.name = "HangingBudBlossom"
cone.rotation_euler = (math.radians(180), math.radians(22), 0.0)
cone.data.materials.append(mat_blossom)
add_toon_outline(cone, 0.004)
cone.parent = root

# 5. CURVED GREEN VINE STEMS + COILED CORKSCREW TENDRIL
v1 = build_sweep_tube("VineLeft", [px_to_w(132, 180, -0.02), px_to_w(95, 168, -0.03), px_to_w(82, 144, -0.03)], 0.012, 0.010, material=mat_vine)
v2 = build_sweep_tube("VineRight", [px_to_w(176, 232, -0.01), px_to_w(218, 258, -0.01), px_to_w(248, 282, -0.02)], 0.014, 0.011, material=mat_vine)
add_toon_outline(v1, 0.0035)
add_toon_outline(v2, 0.0035)
v1.parent = root
v2.parent = root

# Classic spiral corkscrew tendril sweeping lower-left
t_pts = []
for i in range(44):
    u = i / 43.0
    ang = u * math.pi * 6.5
    px = 152.0 - 92.0 * u + 10.0 * math.sin(ang) * math.sin(u * math.pi)
    py = 236.0 + 62.0 * u + 10.0 * math.cos(ang) * math.sin(u * math.pi)
    wy = -0.06 + 0.03 * math.sin(ang)
    t_pts.append(px_to_w(px, py, wy))
tend = build_sweep_tube("PumpkinSpiralTendril", t_pts, 0.0075, 0.0045, radial_segments=8, material=mat_vine)
add_toon_outline(tend, 0.0028)
tend.parent = root

# Locked orthographic camera
cam_d = bpy.data.cameras.new("OrthoCam")
cam_d.type = 'ORTHO'
cam_d.sensor_fit = 'VERTICAL'
cam_d.ortho_scale = world_h * 1.05
cam_o = bpy.data.objects.new("OrthoCam", cam_d)
scene.collection.objects.link(cam_o)
scene.camera = cam_o

def aim(loc):
    cam_o.location = Vector(loc)
    cam_o.rotation_euler = (Vector((0.0, 0.0, world_h * 0.50)) - cam_o.location).to_track_quat('-Z', 'Y').to_euler()

aim((0.0, -4.0, world_h * 0.50))
bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))

for ang, loc in [("000", (0.0, -4.0, 1.0)), ("045", (2.8, -2.8, 1.25)), ("090", (4.0, 0.0, 1.0)), ("180", (0.0, 4.0, 1.0))]:
    aim(loc)
    scene.render.filepath = str(out_dir / f"pump_{ang}.png")
    bpy.ops.render.render(write_still=True)

print("PUMPKIN_PIPELINE_DONE")
'''


def main() -> None:
    out_dir = Path(r"d:\fb videos\3d-python-script-from-images\examples\pumpkin_vine")
    ref_p = out_dir / "ref.png"
    make_step1_lines(ref_p, out_dir / "step1_lines")

    blend_out = out_dir / "pumpkin_vine_final.blend"
    repo_root = Path(__file__).resolve().parents[2]
    code = (
        BLENDER_PUMPKIN_SCRIPT
        .replace("{repo_root}", str(repo_root))
        .replace("{out_dir}", str(out_dir.resolve()))
        .replace("{blend_out}", str(blend_out.resolve()))
    )
    with tempfile.NamedTemporaryFile("w", suffix="_pump.py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        tmp_p = Path(tmp.name)
    try:
        subprocess.run([DEFAULT_BLENDER, "--background", "--python", str(tmp_p)], check=True)
    finally:
        tmp_p.unlink(missing_ok=True)

    tw, th = 360, 360
    panels = [
        ("1. ORIGINAL IMAGE", ref_p),
        ("2. STEP 1 BOUNDARY", out_dir / "step1_lines" / "step1_clean_lines.png"),
        ("3. 3D CARTOON 000°", out_dir / "pump_000.png"),
        ("4. 3D CARTOON 045°", out_dir / "pump_045.png"),
        ("5. 3D CARTOON 090°", out_dir / "pump_090.png"),
        ("6. 3D CARTOON 180°", out_dir / "pump_180.png"),
    ]
    sheet = Image.new("RGB", (tw * 3, th * 2), (255, 255, 255))
    sd = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for i, (label, path) in enumerate(panels):
        r, c = divmod(i, 3)
        ox, oy = c * tw, r * th
        im = Image.open(path).convert("RGB")
        sc = min((tw - 16) / im.width, (th - 46) / im.height)
        nw, nh = max(1, int(im.width * sc)), max(1, int(im.height * sc))
        res = im.resize((nw, nh), Image.Resampling.LANCZOS)
        sheet.paste(res, (ox + (tw - nw) // 2, oy + 32 + (th - 40 - nh) // 2))
        sd.rectangle([ox, oy, ox + tw, oy + 28], fill=(22, 26, 32))
        sd.text((ox + 10, oy + 8), label, fill=(246, 248, 252), font=font)
    sheet_p = out_dir / "pumpkin_master_proof.png"
    sheet.save(sheet_p)
    print(f"SAVED: {blend_out} | {sheet_p}")


if __name__ == "__main__":
    main()
