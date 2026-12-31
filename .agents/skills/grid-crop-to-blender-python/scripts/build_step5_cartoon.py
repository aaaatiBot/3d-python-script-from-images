#!/usr/bin/env python3
"""Step 5 — 2D-in-3D Cartoon look with hierarchical black ink borders (`build_step5_cartoon.py`).

Uses the exact Step 3 wireframe structure & Step 4 3D geometry:
  - BOLD black outer silhouette border (inverted-hull Solidify with flipped normals,
    backface-culled jet-black ink material) -> looks 2D from ANY 360° camera angle!
  - THIN black internal wireframe ink lines (from the Step 3 flower/rim/mouth curves)
    -> thickness strictly scales with visual importance (outer boundary > flower rim > inner lines)
  - Crisp 2-tone cel/toon shading on the vase, 6 Gerbera blooms, calyxes, and stems.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

DEFAULT_BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"

BLENDER_CARTOON_SCRIPT = r'''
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

from generators.radial_layers import build_layered_radial_flower
from generators.sweep_curve import build_sweep_tube
from generators.pattern_and_material import hex_to_linear_rgba

cfg = json.loads(Path(r"{cfg_json}").read_text(encoding="utf-8"))
out_dir = Path(r"{out_dir}")
blend_out = Path(r"{blend_out}")

world_h = cfg["world_h"]
world_w = cfg["world_w"]
cx = cfg["vase_cx"]
profile = cfg["vase_profile_zr"]

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.view_settings.view_transform = 'Standard'
scene.view_settings.look = 'None'
scene.view_settings.exposure = 0.0
scene.view_settings.gamma = 1.0
scene.render.resolution_x = 420
scene.render.resolution_y = 760
scene.render.film_transparent = False
scene.render.use_freestyle = False
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGB'

# Pure white world (#FFFFFF)
if scene.world is None:
    scene.world = bpy.data.worlds.new("PureWhiteWorld")
w = scene.world
if w.node_tree is None:
    w.use_nodes = True
bg = w.node_tree.nodes.get("Background")
bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
bg.inputs["Strength"].default_value = 0.9

# Directional Sun light for crisp 2-tone cartoon shadow boundary
sun_d = bpy.data.lights.new("ToonSun", type='SUN')
sun_d.energy = 3.2
sun_o = bpy.data.objects.new("ToonSun", sun_d)
scene.collection.objects.link(sun_o)
sun_o.rotation_euler = (math.radians(52), math.radians(12), math.radians(-28))

# Pure jet-black backface-culled ink outline material (for bold inverted-hull outer borders)
mat_outline = bpy.data.materials.new("ToonOutlineInk")
if mat_outline.node_tree is None:
    mat_outline.use_nodes = True
mat_outline.use_backface_culling = True
ont = mat_outline.node_tree
ont.nodes.clear()
o_out = ont.nodes.new("ShaderNodeOutputMaterial")
o_em = ont.nodes.new("ShaderNodeEmission")
o_em.inputs["Color"].default_value = (0.02, 0.02, 0.03, 1.0)
o_em.inputs["Strength"].default_value = 1.0
ont.links.new(o_em.outputs["Emission"], o_out.inputs["Surface"])

# Thin internal wireframe line ink material
mat_inner_ink = bpy.data.materials.new("InnerWireInk")
if mat_inner_ink.node_tree is None:
    mat_inner_ink.use_nodes = True
int_nt = mat_inner_ink.node_tree
int_nt.nodes.clear()
i_out = int_nt.nodes.new("ShaderNodeOutputMaterial")
i_em = int_nt.nodes.new("ShaderNodeEmission")
i_em.inputs["Color"].default_value = (0.05, 0.05, 0.07, 1.0)
i_em.inputs["Strength"].default_value = 1.0
int_nt.links.new(i_em.outputs["Emission"], i_out.inputs["Surface"])

# 2-tone cel/toon shader builder (crisp cartoon shading!)
def make_toon_mat(name, base_hex, shadow_factor=0.72, threshold=0.38):
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
    diff.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    s2rgb = nt.nodes.new("ShaderNodeShaderToRGB")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = 'CONSTANT'
    base_rgba = hex_to_linear_rgba(base_hex)
    dark_rgba = (base_rgba[0]*shadow_factor, base_rgba[1]*shadow_factor, base_rgba[2]*shadow_factor, 1.0)
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = dark_rgba
    ramp.color_ramp.elements[1].position = threshold
    ramp.color_ramp.elements[1].color = base_rgba
    nt.links.new(diff.outputs["BSDF"], s2rgb.inputs["Shader"])
    nt.links.new(s2rgb.outputs["Color"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], out.inputs["Surface"])
    return mat

# Helper: attach BOLD inverted-hull outer cartoon border (visible from EVERY 360° angle!)
def add_outer_hull_outline(obj, thickness):
    if mat_outline.name not in [m.name for m in obj.data.materials if m]:
        obj.data.materials.append(mat_outline)
    mat_idx = len(obj.data.materials) - 1
    mod = obj.modifiers.new(name="CartoonOutline", type='SOLIDIFY')
    mod.thickness = -float(thickness)
    mod.offset = 1.0
    mod.use_flip_normals = True
    mod.material_offset = mat_idx
    mod.use_quality_normals = True

# Helper: thin wireframe curve accent (importance-scaled thickness!)
def add_thin_curve(name, pts, bevel, closed=False, parent=None):
    cd = bpy.data.curves.new(name=name, type='CURVE')
    cd.dimensions = '3D'
    cd.bevel_depth = bevel
    cd.bevel_resolution = 1
    sp = cd.splines.new('POLY')
    sp.points.add(len(pts) - 1)
    for i, (x, y, z) in enumerate(pts):
        sp.points[i].co = (x, y, z, 1.0)
    sp.use_cyclic_u = closed
    obj = bpy.data.objects.new(name, cd)
    obj.data.materials.append(mat_inner_ink)
    scene.collection.objects.link(obj)
    if parent:
        obj.parent = parent
    return obj

root = bpy.data.objects.new("flower_vase_cartoon_3d", None)
scene.collection.objects.link(root)

# 1. VASE — cel-shaded cream ceramic + BOLD outer boundary border + THIN rim/mouth wireframe lines
mat_vase = make_toon_mat("ToonVaseCream", "#DCD2BC", shadow_factor=0.78, threshold=0.32)
mat_vase_in = make_toon_mat("ToonVaseInside", "#40382C", shadow_factor=0.65, threshold=0.50)

wall_t = 0.022
radial_segs = 64
z_top, r_top = profile[-1]
z_floor = z_top - 0.52

bm = bmesh.new()
loop = [(z, r, 0) for z, r in profile]
for z, r in reversed(profile):
    if z < z_floor:
        break
    loop.append((z, max(0.015, r - wall_t), 1))
loop.append((z_floor, 0.004, 1))
rings = []
for z, r, m_idx in loop:
    ring = [bm.verts.new((cx + math.cos(2*math.pi*s/radial_segs)*r, math.sin(2*math.pi*s/radial_segs)*r, z)) for s in range(radial_segs)]
    rings.append((ring, m_idx))
for i in range(len(rings) - 1):
    r0, m0 = rings[i]
    r1, m1 = rings[i + 1]
    for s in range(radial_segs):
        sn = (s + 1) % radial_segs
        bm.faces.new((r0[s], r0[sn], r1[sn], r1[s])).material_index = 0
bm.faces.new(list(reversed(rings[0][0]))).material_index = 0
bm.faces.new(rings[-1][0]).material_index = 1
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

vm = bpy.data.meshes.new("ToonVase3D")
bm.to_mesh(vm)
bm.free()
for p in vm.polygons:
    p.use_smooth = True
v_obj = bpy.data.objects.new("ToonVase3D", vm)
scene.collection.objects.link(v_obj)
v_obj.data.materials.append(mat_vase)
v_obj.data.materials.append(mat_vase_in)
# BOLDEST outer black border on the hero vase silhouette!
add_outer_hull_outline(v_obj, thickness=0.013)
v_obj.parent = root

# Thin internal rim & hollow mouth wireframe rings (lower importance -> thinner!)
rim_ring = [(cx + math.cos(2*math.pi*s/40)*r_top, math.sin(2*math.pi*s/40)*r_top, z_top) for s in range(40)]
add_thin_curve("VaseRimLine", rim_ring, bevel=0.0020, closed=True, parent=root)
r_in = max(0.02, r_top * 0.64)
in_ring = [(cx + math.cos(2*math.pi*s/32)*r_in, math.sin(2*math.pi*s/32)*r_in, z_top) for s in range(32)]
add_thin_curve("VaseMouthInnerLine", in_ring, bevel=0.0014, closed=True, parent=root)

# 2. 6 CARTOON FLOWERS — cel-shaded + MEDIUM outer petal borders + THIN inner center/halo wireframe lines
flower_pal = {
    "yellow":   ("#FFE420", "#1E1410"),
    "burgundy": ("#851038", "#A0A430"),
    "pink":     ("#F79DC4", "#221310"),
    "red":      ("#CF1C10", "#3B2814"),
    "white":    ("#F5F2EA", "#B8B040"),
    "peach":    ("#F8BF9E", "#221212"),
}
mat_stem = make_toon_mat("ToonStemGreen", "#56752B", shadow_factor=0.72, threshold=0.35)
mat_calyx = make_toon_mat("ToonCalyxGreen", "#4F6E26", shadow_factor=0.72, threshold=0.35)

for idx, f in enumerate(cfg["flowers"]):
    fx, fy, fz = f["world_xyz"]
    rx, ry, rz = f["rot_xyz_deg"]
    rot_m = Euler((math.radians(rx), math.radians(ry), math.radians(rz)), 'XYZ').to_matrix()
    p_hex, c_hex = flower_pal[f["name"]]

    mat_p = make_toon_mat(f"ToonPetal_{f['name']}", p_hex, shadow_factor=0.74, threshold=0.36)
    mat_c = make_toon_mat(f"ToonCenter_{f['name']}", c_hex, shadow_factor=0.68, threshold=0.45)

    head = build_layered_radial_flower(
        name=f"ToonFlower_{f['name']}",
        outer_radius=f["outer_r"],
        center_radius_x=f["c_rx"],
        center_radius_y=f["c_ry"],
        center_height=0.009,
        petal_hex=p_hex,
        center_hex=c_hex,
        mat_petal=mat_p,
        mat_center=mat_c,
        seed=500 + idx,
    )
    head.location = Vector((fx, fy, fz))
    head.rotation_euler = (math.radians(rx), math.radians(ry), math.radians(rz))
    # MEDIUM black cartoon border around every flower petal!
    add_outer_hull_outline(head, thickness=0.0038)
    head.parent = root

    # THIN internal wireframe lines on center oval & halo ring (lower importance -> thinner!)
    def to_w(local_pt):
        return tuple(rot_m @ Vector(local_pt))

    f_lines = bpy.data.objects.new(f"InnerLines_{f['name']}", None)
    f_lines.location = Vector((fx, fy, fz))
    scene.collection.objects.link(f_lines)
    f_lines.parent = root

    c_pts = [to_w((math.cos(2*math.pi*s/24)*f["c_rx"], math.sin(2*math.pi*s/24)*f["c_ry"], 0.011)) for s in range(24)]
    add_thin_curve(f"InnerCenterRing_{idx}", c_pts, bevel=0.0013, closed=True, parent=f_lines)
    h_pts = [to_w((math.cos(2*math.pi*s/24)*f["c_rx"]*1.24, math.sin(2*math.pi*s/24)*f["c_ry"]*1.24, 0.008)) for s in range(24)]
    add_thin_curve(f"InnerHaloRing_{idx}", h_pts, bevel=0.0009, closed=True, parent=f_lines)

    # Green calyx back dome + medium outline
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=f["c_rx"] * 0.92, location=(0.0, 0.0, -0.020))
    calyx = bpy.context.active_object
    calyx.name = f"ToonCalyx_{idx}"
    calyx.scale = (1.0, 1.0, 0.68)
    for p in calyx.data.polygons:
        p.use_smooth = True
    calyx.data.materials.append(mat_calyx)
    add_outer_hull_outline(calyx, thickness=0.0036)
    calyx.parent = head

    # Curved stem + medium-bold outline
    mouth_z = z_top - 0.14
    sx_b = cx + (fx - cx) * 0.24
    sy_b = fy * 0.20
    stem_pts = [
        (sx_b, sy_b, mouth_z),
        (sx_b + (fx - sx_b) * 0.35, sy_b + (fy - sy_b) * 0.35, mouth_z + (fz - mouth_z) * 0.35),
        (sx_b + (fx - sx_b) * 0.72, sy_b + (fy - sy_b) * 0.72 + 0.018, mouth_z + (fz - mouth_z) * 0.72),
        tuple(Vector((fx, fy, fz)) + (rot_m @ Vector((0.0, 0.0, -0.026)))),
    ]
    st = build_sweep_tube(f"ToonStem_{idx}", stem_pts, radius_start=0.0090, radius_end=0.0072, radial_segments=10, samples_per_seg=6, material=mat_stem)
    add_outer_hull_outline(st, thickness=0.0032)
    st.parent = root

# Locked orthographic camera
cam_data = bpy.data.cameras.new("CartoonCam")
cam_data.type = 'ORTHO'
cam_data.sensor_fit = 'VERTICAL'
cam_data.ortho_scale = world_h * 1.06
cam_obj = bpy.data.objects.new("CartoonCam", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

def aim(loc, target=(cx, 0.0, world_h * 0.50)):
    cam_obj.location = Vector(loc)
    cam_obj.rotation_euler = (Vector(target) - cam_obj.location).to_track_quat('-Z', 'Y').to_euler()

aim((cx, -4.0, world_h * 0.50))
bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))

for fname, loc in [
    ("toon_000.png", (cx, -4.0, world_h * 0.50)),
    ("toon_045.png", (cx + 2.8, -2.8, world_h * 0.56)),
    ("toon_090.png", (cx + 4.0, 0.0, world_h * 0.50)),
    ("toon_180.png", (cx, 4.0, world_h * 0.50)),
]:
    aim(loc)
    scene.render.filepath = str(out_dir / fname)
    bpy.ops.render.render(write_still=True)

print("CARTOON_3D_DONE")
'''


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 5: 2D-in-3D cartoon look with tiered black borders.")
    parser.add_argument("--wire-config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    blend_out = out_dir / "flower_vase_cartoon.blend"
    repo_root = Path(__file__).resolve().parents[4]

    code = (
        BLENDER_CARTOON_SCRIPT
        .replace("{repo_root}", str(repo_root))
        .replace("{cfg_json}", str(args.wire_config.resolve()))
        .replace("{out_dir}", str(out_dir.resolve()))
        .replace("{blend_out}", str(blend_out.resolve()))
    )
    with tempfile.NamedTemporaryFile("w", suffix="_cartoon.py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        tmp_p = Path(tmp.name)
    try:
        subprocess.run([DEFAULT_BLENDER, "--background", "--python", str(tmp_p)], check=True)
    finally:
        tmp_p.unlink(missing_ok=True)

    tw, th = 320, 620
    sheet = Image.new("RGB", (tw * 4, th), (255, 255, 255))
    sd = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for i, (label, fname) in enumerate([
        ("CARTOON 2D-IN-3D: 000°", "toon_000.png"),
        ("CARTOON 2D-IN-3D: 045°", "toon_045.png"),
        ("CARTOON 2D-IN-3D: 090°", "toon_090.png"),
        ("CARTOON 2D-IN-3D: 180°", "toon_180.png"),
    ]):
        im = Image.open(out_dir / fname).convert("RGB")
        sc = min((tw - 14) / im.width, (th - 46) / im.height)
        nw, nh = max(1, int(im.width * sc)), max(1, int(im.height * sc))
        res = im.resize((nw, nh), Image.Resampling.LANCZOS)
        sheet.paste(res, (i * tw + (tw - nw) // 2, 34 + (th - 42 - nh) // 2))
        sd.rectangle([i * tw, 0, (i + 1) * tw, 30], fill=(22, 26, 32))
        sd.text((i * tw + 10, 9), label, fill=(246, 248, 252), font=font)
    sheet_p = out_dir / "cartoon_4views.png"
    sheet.save(sheet_p)
    print(f"SAVED: {blend_out} | {sheet_p}")


if __name__ == "__main__":
    main()
