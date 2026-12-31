#!/usr/bin/env python3
"""Step 6 — Object-aware cartoon texture overlays & translucency-driven rendering (`build_cucumber_step6.py`).

Applies Step 6 rules directly onto the clean boundary-locked cucumber vine:
  1. Object identification: 2 mature cucumbers + 1 baby, 5 leaves, 2 yellow blossoms, stem, tendril.
  2. Texture overlays in crisp cartoon ink style:
       - Cucumbers: small raised cartoon bumps/warts on body + thin black ridge/bump accents (opaque, harsh shadow!)
       - Leaves: crisp black-ink radiating vein mesh overlay (central midrib + branching lateral veins!)
       - Blossoms: multi-petal layered yellow blossoms with warm orange-yellow -> bright yellow gradient
  3. Translucency-aware rendering:
       - Cucumbers: solid opaque (`subsurface=0.0`), harsh deep cel shadow
       - Leaves: thin translucent (`subsurface=0.58`), soft warm backlit light pass & softer shadow
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

DEFAULT_BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"

BLENDER_STEP6_SCRIPT = r'''
import bpy
import bmesh
import json
import math
import random
import sys
from mathutils import Vector
from pathlib import Path

repo_root = Path(r"{repo_root}")
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from generators.sweep_curve import build_sweep_tube

data = json.loads(Path(r"{data_json}").read_text(encoding="utf-8"))
out_dir = Path(r"{out_dir}")
blend_out = Path(r"{blend_out}")

rw, rh = data["size_px"]
world_h = data["world_h"]
world_w = data["world_w"]

def px_to_w(px, py, wy=0.0):
    return ((px / float(rw) - 0.5) * world_w, wy, (1.0 - py / float(rh)) * world_h)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.view_settings.view_transform = 'Standard'
scene.view_settings.look = 'None'
scene.view_settings.exposure = 0.0
scene.view_settings.gamma = 1.0
scene.render.resolution_x = rw * 2
scene.render.resolution_y = rh * 2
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
bg.inputs["Strength"].default_value = 0.90

# Upper-left key light (creates HARSH shadow on solid cucumbers, SOFT backlit glow on leaves!)
sun_d = bpy.data.lights.new("KeySun", type='SUN')
sun_d.energy = 3.2
sun_d.angle = math.radians(1.5)
sun_o = bpy.data.objects.new("KeySun", sun_d)
scene.collection.objects.link(sun_o)
sun_o.rotation_euler = (math.radians(52), math.radians(12), math.radians(-28))

# Gentle backlight specifically to show leaf translucency!
rim_d = bpy.data.lights.new("LeafBacklight", type='AREA')
rim_d.energy = 45.0
rim_d.size = 2.6
rim_o = bpy.data.objects.new("LeafBacklight", rim_d)
scene.collection.objects.link(rim_o)
rim_o.location = Vector((0.4, 2.2, 0.8))
rim_o.rotation_euler = (Vector((0.0, 0.0, 0.6)) - rim_o.location).to_track_quat('-Z', 'Y').to_euler()

def hex_to_lin(h):
    h = h.lstrip("#")
    r, g, b = int(h[0:2], 16)/255.0, int(h[2:4], 16)/255.0, int(h[4:6], 16)/255.0
    tl = lambda c: ((c+0.055)/1.055)**2.4 if c > 0.04045 else c/12.92
    return (tl(r), tl(g), tl(b), 1.0)

def make_solid_toon_mat(name, base_hex, sh_f=0.52, th=0.40):
    """OPAQUE solid cartoon material — harsh deep shadow (cucumbers, stems)."""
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
    b = hex_to_lin(base_hex)
    rmp.color_ramp.elements[0].position = 0.0
    rmp.color_ramp.elements[0].color = (b[0]*sh_f, b[1]*sh_f, b[2]*sh_f, 1.0)
    rmp.color_ramp.elements[1].position = th
    rmp.color_ramp.elements[1].color = b
    nt.links.new(diff.outputs["BSDF"], s2r.inputs["Shader"])
    nt.links.new(s2r.outputs["Color"], rmp.inputs["Fac"])
    nt.links.new(rmp.outputs["Color"], out.inputs["Surface"])
    return m

def make_translucent_leaf_mat(name, base_hex, glow_hex):
    """TRANSLUCENT thin leaf material — light passes softly through (subsurface + softer shadow!)."""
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
        bsdf.inputs["Subsurface Weight"].default_value = 0.58
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = 0.14
    transl = nt.nodes.new("ShaderNodeBsdfTranslucent")
    transl.inputs["Color"].default_value = hex_to_lin(glow_hex)
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = 0.28
    nt.links.new(bsdf.outputs["BSDF"], mix.inputs[1])
    nt.links.new(transl.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return m

def make_gradient_blossom_mat(name, inner_hex, outer_hex):
    """Soft yellow gradient blossom material (warm golden-orange base -> bright yellow tip)."""
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    grad = nt.nodes.new("ShaderNodeTexGradient")
    grad.gradient_type = 'SPHERICAL'
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = hex_to_lin(outer_hex)
    ramp.color_ramp.elements[1].position = 0.72
    ramp.color_ramp.elements[1].color = hex_to_lin(inner_hex)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.48
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.35
    nt.links.new(tc.outputs["Object"], grad.inputs["Vector"])
    nt.links.new(grad.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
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

mat_vein = bpy.data.materials.new("LeafVeinInk")
if mat_vein.node_tree is None:
    mat_vein.use_nodes = True
mat_vein.node_tree.nodes.clear()
vo = mat_vein.node_tree.nodes.new("ShaderNodeOutputMaterial")
ve = mat_vein.node_tree.nodes.new("ShaderNodeEmission")
ve.inputs["Color"].default_value = (0.06, 0.09, 0.03, 1.0)
mat_vein.node_tree.links.new(ve.outputs["Emission"], vo.inputs["Surface"])

def add_toon_outline(obj, thickness):
    obj.data.materials.append(mat_ink)
    mod = obj.modifiers.new("CartoonOutline", type='SOLIDIFY')
    mod.thickness = -float(thickness)
    mod.offset = 1.0
    mod.use_flip_normals = True
    mod.material_offset = len(obj.data.materials) - 1
    mod.use_quality_normals = True

def add_ink_curve(name, pts, bevel=0.0022, parent=None):
    cd = bpy.data.curves.new(name=name, type='CURVE')
    cd.dimensions = '3D'
    cd.bevel_depth = bevel
    cd.bevel_resolution = 1
    sp = cd.splines.new('POLY')
    sp.points.add(len(pts) - 1)
    for i, (x, y, z) in enumerate(pts):
        sp.points[i].co = (x, y, z, 1.0)
    obj = bpy.data.objects.new(name, cd)
    obj.data.materials.append(mat_vein)
    scene.collection.objects.link(obj)
    if parent:
        obj.parent = parent
    return obj

def make_bumpy_cartoon_cucumber(name, p_top, p_bot, radius, mat, outline=0.010, add_bumps=True, seed=7):
    v0, v1 = Vector(p_top), Vector(p_bot)
    axis = v1 - v0
    z_dir = axis.normalized()
    up = Vector((0.0, 1.0, 0.0)) if abs(z_dir.y) < 0.9 else Vector((1.0, 0.0, 0.0))
    x_dir = z_dir.cross(up).normalized()
    y_dir = z_dir.cross(x_dir).normalized()

    bm = bmesh.new()
    rings = []
    segs_l, segs_r = 28, 32
    for i in range(segs_l + 1):
        t = i / float(segs_l)
        prof = math.sin(math.pi * (0.03 + 0.94 * t)) ** 0.34
        c = v0 + axis * t + x_dir * (0.008 * math.sin(t * math.pi))
        rr = max(0.004, radius * prof)
        ring = []
        for s in range(segs_r):
            ang = 2.0 * math.pi * s / segs_r
            ridge = 1.0 + 0.025 * math.cos(ang * 7.0)
            ring.append(bm.verts.new(c + (x_dir * math.cos(ang) + y_dir * math.sin(ang)) * rr * ridge))
        rings.append(ring)
    for i in range(segs_l):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(segs_r):
            sn = (s + 1) % segs_r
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
    obj.data.materials.append(mat)
    scene.collection.objects.link(obj)
    add_toon_outline(obj, outline)

    if add_bumps:
        rng = random.Random(seed)
        # Small stylized raised cartoon bumps/warts scattered along cucumber body!
        for b_i in range(28):
            t = 0.14 + 0.72 * (b_i / 27.0) + rng.uniform(-0.02, 0.02)
            t = max(0.10, min(0.88, t))
            ang = rng.uniform(0, 2.0 * math.pi)
            prof = math.sin(math.pi * (0.03 + 0.94 * t)) ** 0.34
            c = v0 + axis * t + x_dir * (0.008 * math.sin(t * math.pi))
            nrm = (x_dir * math.cos(ang) + y_dir * math.sin(ang)).normalized()
            pos = c + nrm * (radius * prof * 0.98)
            bpy.ops.mesh.primitive_uv_sphere_add(segments=8, ring_count=6, radius=0.0135 * rng.uniform(0.8, 1.2), location=pos)
            bump = bpy.context.active_object
            bump.name = f"{name}_Bump_{b_i}"
            bump.data.materials.append(mat)
            add_toon_outline(bump, 0.0026)
            bump.parent = obj

        # Thin black cartoon longitudinal ridge curves hugging front side
        for r_ang in (-0.42, 0.38):
            pts = []
            for i in range(12):
                t = 0.12 + 0.76 * (i / 11.0)
                prof = math.sin(math.pi * (0.03 + 0.94 * t)) ** 0.34
                c = v0 + axis * t + x_dir * (0.008 * math.sin(t * math.pi))
                nrm = (x_dir * math.cos(r_ang - math.pi*0.5) + y_dir * math.sin(r_ang - math.pi*0.5)).normalized()
                pts.append(tuple(c + nrm * (radius * prof * 1.02)))
            add_ink_curve(f"{name}_Ridge_{r_ang:.2f}", pts, bevel=0.0016, parent=obj)

    return obj

def make_veined_translucent_leaf(name, poly_xz, y_offset, cup_depth, thick, mat, outline=0.0065):
    n = len(poly_xz)
    cx = sum(p[0] for p in poly_xz) / n
    cz = sum(p[1] for p in poly_xz) / n
    bm = bmesh.new()
    rings_f, rings_b = [], []
    for u in (0.38, 0.72, 1.0):
        rf, rb = [], []
        for x, z in poly_xz:
            px = cx + (x - cx) * u
            pz = cz + (z - cz) * u
            cup = -cup_depth * (u * u)
            ht = thick * 0.5 * (1.0 - 0.5 * u)
            rf.append(bm.verts.new((px, y_offset + cup - ht, pz)))
            rb.append(bm.verts.new((px, y_offset + cup + ht, pz)))
        rings_f.append(rf)
        rings_b.append(rb)
    cf = bm.verts.new((cx, y_offset - thick * 0.5, cz))
    cb = bm.verts.new((cx, y_offset + thick * 0.5, cz))
    for s in range(n):
        sn = (s + 1) % n
        bm.faces.new((cf, rings_f[0][s], rings_f[0][sn]))
        bm.faces.new((cb, rings_b[0][sn], rings_b[0][s]))
    for ri in range(2):
        for s in range(n):
            sn = (s + 1) % n
            bm.faces.new((rings_f[ri][s], rings_f[ri+1][s], rings_f[ri+1][sn], rings_f[ri][sn]))
            bm.faces.new((rings_b[ri][sn], rings_b[ri+1][sn], rings_b[ri+1][s], rings_b[ri][s]))
    for s in range(n):
        sn = (s + 1) % n
        bm.faces.new((rings_f[-1][s], rings_b[-1][s], rings_b[-1][sn], rings_f[-1][sn]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat)
    scene.collection.objects.link(obj)
    add_toon_outline(obj, outline)

    # CRISP BLACK-INK RADIATING LEAF VEIN OVERLAY (hugging front cupped surface!)
    vein_indices = [int(round(i * n / 5.0)) % n for i in range(5)]
    for vi in vein_indices:
        tx, tz = poly_xz[vi]
        pts = []
        for s in range(5):
            u = 0.0 + 0.80 * (s / 4.0)
            px = cx + (tx - cx) * u
            pz = cz + (tz - cz) * u
            py = y_offset - cup_depth * (u * u) - thick * 0.65
            pts.append((px, py, pz))
        add_ink_curve(f"{name}_Vein_{vi}", pts, bevel=0.0020, parent=obj)
        # 2 delicate lateral side veins branching off each primary vein
        for branch_u, side in ((0.38, 1), (0.62, -1)):
            bx = cx + (tx - cx) * branch_u
            bz = cz + (tz - cz) * branch_u
            by = y_offset - cup_depth * (branch_u * branch_u) - thick * 0.65
            dx, dz = (tx - cx), (tz - cz)
            perp_x, perp_z = -dz * side * 0.24, dx * side * 0.24
            ex = bx + dx * 0.16 + perp_x
            ez = bz + dz * 0.16 + perp_z
            ey = y_offset - cup_depth * min(0.95, (branch_u + 0.16) ** 2) - thick * 0.65
            add_ink_curve(f"{name}_SubVein_{vi}_{side}", [(bx, by, bz), (ex, ey, ez)], bevel=0.0012, parent=obj)
    return obj

def make_multipetal_blossom(name, center_xyz, scale_r, mat, outline=0.0028):
    parent = bpy.data.objects.new(name, None)
    parent.location = Vector(center_xyz)
    scene.collection.objects.link(parent)
    for k in range(6):
        ang = 2.0 * math.pi * k / 6.0
        px = math.cos(ang) * scale_r * 0.85
        pz = math.sin(ang) * scale_r * 0.85
        bpy.ops.mesh.primitive_uv_sphere_add(segments=10, ring_count=6, radius=scale_r * 0.68, location=(px, 0.0, pz))
        pet = bpy.context.active_object
        pet.name = f"{name}_Petal_{k}"
        pet.scale = (1.1, 0.35, 0.72)
        pet.rotation_euler = (0.0, -ang, 0.0)
        pet.data.materials.append(mat)
        add_toon_outline(pet, outline)
        pet.parent = parent
    return parent

root = bpy.data.objects.new("cucumber_vine_step6_final", None)
scene.collection.objects.link(root)

# OPAQUE solid harsh-shadow cucumbers vs TRANSLUCENT soft-shadow leaves!
mat_cuc = make_solid_toon_mat("SolidOpaqueCucumber", "#2E621A", sh_f=0.48, th=0.40)
mat_stem = make_solid_toon_mat("SolidStem", "#7FB026", sh_f=0.60, th=0.38)
mat_tendril = make_solid_toon_mat("SolidTendril", "#CBE286", sh_f=0.72, th=0.35)
mat_brown = make_solid_toon_mat("SolidTipBrown", "#5A462C", sh_f=0.55, th=0.42)
mat_leaf = make_translucent_leaf_mat("TranslucentLeaf", "#8AD01A", "#D8F25A")
mat_blossom = make_gradient_blossom_mat("GradientBlossom", "#F09B0E", "#FFE838")

c1 = make_bumpy_cartoon_cucumber("Cucumber_Left", px_to_w(88, 92, -0.02), px_to_w(83, 208, 0.01), radius=0.118, mat=mat_cuc, outline=0.010, add_bumps=True, seed=11)
c2 = make_bumpy_cartoon_cucumber("Cucumber_Right", px_to_w(130, 66, 0.03), px_to_w(150, 174, 0.05), radius=0.122, mat=mat_cuc, outline=0.010, add_bumps=True, seed=23)
t1 = make_bumpy_cartoon_cucumber("Tip_Left", px_to_w(83, 206, 0.01), px_to_w(84, 217, 0.01), radius=0.016, mat=mat_brown, outline=0.003, add_bumps=False)
t2 = make_bumpy_cartoon_cucumber("Tip_Right", px_to_w(150, 172, 0.05), px_to_w(156, 183, 0.05), radius=0.016, mat=mat_brown, outline=0.003, add_bumps=False)
cb = make_bumpy_cartoon_cucumber("Cucumber_Baby", px_to_w(115, 29, 0.0), px_to_w(91, 30, 0.0), radius=0.026, mat=mat_stem, outline=0.004, add_bumps=False)
for o in (c1, c2, t1, t2, cb):
    o.parent = root

fl1 = make_multipetal_blossom("Blossom_Left", px_to_w(81, 31, 0.0), 0.028, mat_blossom)
fl2 = make_multipetal_blossom("Blossom_Right", px_to_w(145, 16, 0.0), 0.020, mat_blossom)
fl1.parent = root
fl2.parent = root

for lname, spec in data["leaves"].items():
    lf = make_veined_translucent_leaf(lname, spec["poly"], y_offset=spec["y_off"], cup_depth=spec["cup"], thick=0.012, mat=mat_leaf, outline=0.0065)
    lf.parent = root

stem = build_sweep_tube(
    "MainVineStem",
    [px_to_w(117, 4, 0.01), px_to_w(114, 52, 0.01), px_to_w(108, 92, 0.01), px_to_w(116, 165, 0.02), px_to_w(125, 248, 0.03)],
    radius_start=0.015, radius_end=0.010, radial_segments=10, material=mat_stem,
)
add_toon_outline(stem, 0.0040)
stem.parent = root

tendril = build_sweep_tube(
    "VineTendril",
    [px_to_w(107, 94, -0.02), px_to_w(112, 148, -0.04), px_to_w(125, 204, -0.06), px_to_w(138, 256, -0.07), px_to_w(144, 288, -0.08), px_to_w(136, 297, -0.08), px_to_w(131, 290, -0.07)],
    radius_start=0.0075, radius_end=0.0040, radial_segments=8, material=mat_tendril,
)
add_toon_outline(tendril, 0.0028)
tendril.parent = root

cam_d = bpy.data.cameras.new("LockedOrthoCam")
cam_d.type = 'ORTHO'
cam_d.sensor_fit = 'VERTICAL'
cam_d.ortho_scale = world_h
cam_o = bpy.data.objects.new("LockedOrthoCam", cam_d)
scene.collection.objects.link(cam_o)
scene.camera = cam_o

def aim(loc):
    cam_o.location = Vector(loc)
    cam_o.rotation_euler = (Vector((0.0, 0.0, world_h * 0.5)) - cam_o.location).to_track_quat('-Z', 'Y').to_euler()

aim((0.0, -4.0, world_h * 0.5))
bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))

for ang, loc in [("000", (0.0, -4.0, world_h * 0.5)), ("045", (2.8, -2.8, world_h * 0.55)), ("090", (4.0, 0.0, world_h * 0.5)), ("180", (0.0, 4.0, world_h * 0.5))]:
    aim(loc)
    scene.render.filepath = str(out_dir / f"step6_{ang}.png")
    bpy.ops.render.render(write_still=True)

print("STEP6_FINAL_DONE")
'''


def main() -> None:
    out_dir = Path(r"d:\fb videos\3d-python-script-from-images\examples\cucumber_vine\step6_final")
    out_dir.mkdir(parents=True, exist_ok=True)
    data_p = Path(r"d:\fb videos\3d-python-script-from-images\examples\cucumber_vine\clean_cartoon_v2\clean_data.json")
    ref_p = Path(r"d:\fb videos\3d-python-script-from-images\examples\cucumber_vine\ref_white.png")
    blend_out = out_dir / "cucumber_vine_step6_final.blend"
    repo_root = Path(__file__).resolve().parents[2]

    code = (
        BLENDER_STEP6_SCRIPT
        .replace("{repo_root}", str(repo_root))
        .replace("{data_json}", str(data_p.resolve()))
        .replace("{out_dir}", str(out_dir.resolve()))
        .replace("{blend_out}", str(blend_out.resolve()))
    )
    with tempfile.NamedTemporaryFile("w", suffix="_cuc_s6.py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        tmp_p = Path(tmp.name)
    try:
        subprocess.run([DEFAULT_BLENDER, "--background", "--python", str(tmp_p)], check=True)
    finally:
        tmp_p.unlink(missing_ok=True)

    tw, th = 290, 500
    panels = [
        ("1. ORIGINAL PNG", ref_p),
        ("2. STEP 6 FRONT 000°", out_dir / "step6_000.png"),
        ("3. STEP 6 3/4 045°", out_dir / "step6_045.png"),
        ("4. STEP 6 SIDE 090°", out_dir / "step6_090.png"),
        ("5. STEP 6 BACK 180°", out_dir / "step6_180.png"),
    ]
    sheet = Image.new("RGB", (tw * len(panels), th), (255, 255, 255))
    sd = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for i, (label, path) in enumerate(panels):
        im = Image.open(path).convert("RGB")
        sc = min((tw - 14) / im.width, (th - 44) / im.height)
        nw, nh = max(1, int(im.width * sc)), max(1, int(im.height * sc))
        res = im.resize((nw, nh), Image.Resampling.LANCZOS)
        sheet.paste(res, (i * tw + (tw - nw) // 2, 32 + (th - 40 - nh) // 2))
        sd.rectangle([i * tw, 0, (i + 1) * tw, 28], fill=(22, 26, 32))
        sd.text((i * tw + 8, 8), label, fill=(246, 248, 252), font=font)
    sheet_p = out_dir / "step6_final_proof.png"
    sheet.save(sheet_p)
    print(f"SAVED: {blend_out} | {sheet_p}")


if __name__ == "__main__":
    main()
