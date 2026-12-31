#!/usr/bin/env python3
"""Step 4 (Stolen PNG Texture UV Projection) — DO NOT change Step 3 wireframe!

Projects the REAL photographic texture straight from `ref.png` onto the exact
locked Step 3 3D wireframe geometry (petal by petal, center by center, vase & stems)
using view-consistent AR-1-to-3 normal blending:
  - Front-facing normals show the exact stolen PNG texture (real petals, centers, gradients, vase shading)
  - Side / back normals smoothly blend to matching clean ceramic / petal-back / green calyx tones
    so 045°, 090°, and 180° views stay clean and genuinely 3D!
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEFAULT_BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.float32) / 255.0
    lin = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    x = lin[..., 0] * 0.4124564 + lin[..., 1] * 0.3575761 + lin[..., 2] * 0.1804375
    y = lin[..., 0] * 0.2126729 + lin[..., 1] * 0.7151522 + lin[..., 2] * 0.0721750
    z = lin[..., 0] * 0.0193339 + lin[..., 1] * 0.1191920 + lin[..., 2] * 0.9503041
    xyz = np.stack([x / 0.95047, y / 1.0, z / 1.08883], axis=-1)
    eps, kappa = 0.008856, 903.3
    f = np.where(xyz > eps, np.cbrt(np.maximum(xyz, 0.0)), (kappa * xyz + 16.0) / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], axis=-1)


def extract_clean_ref_white(ref_path: Path, out_white: Path, bg_tol: int = 20) -> np.ndarray:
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
    return white


BLENDER_STOLEN_UV_SCRIPT = r'''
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
from generators.pattern_and_material import hex_to_linear_rgba, make_surface_material

cfg = json.loads(Path(r"{cfg_json}").read_text(encoding="utf-8"))
ref_white_path = r"{ref_white_path}"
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

# Pure white camera background + gentle studio lighting for back/side faces
if scene.world is None:
    scene.world = bpy.data.worlds.new("PureWhiteWorld")
w = scene.world
if w.node_tree is None:
    w.use_nodes = True
wnt = w.node_tree
wnt.nodes.clear()
w_out = wnt.nodes.new("ShaderNodeOutputWorld")
lp = wnt.nodes.new("ShaderNodeLightPath")
bg_cam = wnt.nodes.new("ShaderNodeBackground")
bg_cam.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
bg_cam.inputs["Strength"].default_value = 1.0
bg_lit = wnt.nodes.new("ShaderNodeBackground")
bg_lit.inputs["Color"].default_value = (1.0, 0.99, 0.97, 1.0)
bg_lit.inputs["Strength"].default_value = 0.42
mix_w = wnt.nodes.new("ShaderNodeMixShader")
wnt.links.new(lp.outputs["Is Camera Ray"], mix_w.inputs["Fac"])
wnt.links.new(bg_lit.outputs["Background"], mix_w.inputs[1])
wnt.links.new(bg_cam.outputs["Background"], mix_w.inputs[2])
wnt.links.new(mix_w.outputs["Shader"], w_out.inputs["Surface"])

def add_area(name, loc, energy, size, target):
    d = bpy.data.lights.new(name=name, type='AREA')
    d.energy = energy
    d.size = size
    o = bpy.data.objects.new(name, d)
    scene.collection.objects.link(o)
    o.location = Vector(loc)
    o.rotation_euler = (Vector(target) - o.location).to_track_quat('-Z', 'Y').to_euler()

add_area("Key", (-1.5, -3.2, 2.5), 75.0, 2.8, (cx, 0.0, 1.0))
add_area("Fill", (2.0, -2.6, 1.6), 42.0, 3.2, (cx, 0.0, 1.0))
add_area("Back", (0.2, 3.4, 2.0), 40.0, 3.0, (cx, 0.0, 1.0))

# Load EXACT reference PNG texture once & pack it into the .blend file!
ref_img = bpy.data.images.load(ref_white_path)
ref_img.pack()

# Helper: View-consistent stolen-PNG shader
# Uses world-space normal Y facing camera (-Y) so FRONT faces show the exact
# stolen PNG texture, while SIDE/BACK faces show clean solid 3D shading!
def make_stolen_png_material(name, fallback_hex, roughness=0.55):
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")

    # Branch 1: Exact stolen PNG texture (Emission=1.0 preserves pixel-accurate PNG colors!)
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = ref_img
    tex.extension = 'EXTEND'
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(tex.outputs["Color"], em.inputs["Color"])

    # Branch 2: Clean 3D Principled BSDF for side/back normals (zero stretching!)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba(fallback_hex)
    bsdf.inputs["Roughness"].default_value = roughness

    # Mix by smooth front-facing normal (-Normal.Y)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = -0.35  # pure side -> fallback
    mr.inputs["From Max"].default_value = 0.05   # facing front -> stolen PNG
    mr.clamp = True
    nt.links.new(sep.outputs["Y"], mr.inputs["Value"])

    # Note: mr=0 when Normal.Y <= -0.35 (facing camera at -Y) -> input 1 (Emission PNG!)
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(mr.outputs["Result"], mix.inputs["Fac"])
    nt.links.new(em.outputs["Emission"], mix.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat

def project_ortho_uvs(obj):
    """Map every 3D vertex directly to its exact (u, v) pixel coordinate on ref.png!"""
    mesh = obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    uv_layer = mesh.uv_layers.active.data
    mw = obj.matrix_world
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            v = mw @ mesh.vertices[mesh.loops[li].vertex_index].co
            u = (v.x / world_w) + 0.5
            w_v = v.z / world_h
            uv_layer[li].uv = (max(0.0, min(1.0, u)), max(0.0, min(1.0, w_v)))

root = bpy.data.objects.new("flower_vase_stolen_uv_3d", None)
scene.collection.objects.link(root)

# 1. EXACT Step 3 Vase skinned + stolen PNG texture on front, smooth ceramic on back/side
mat_vase = make_stolen_png_material("VaseStolenUV", "#C9BFAA", roughness=0.52)
mat_vase_in = make_surface_material("VaseInteriorDark", "#332D24", roughness=0.88, noise_variation=0.02)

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
    mi = 1 if (m0 == 1 and m1 == 1) else 0
    for s in range(radial_segs):
        sn = (s + 1) % radial_segs
        bm.faces.new((r0[s], r0[sn], r1[sn], r1[s])).material_index = mi
bm.faces.new(list(reversed(rings[0][0]))).material_index = 0
bm.faces.new(rings[-1][0]).material_index = 1
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

vm = bpy.data.meshes.new("LathedVase3D")
bm.to_mesh(vm)
bm.free()
for p in vm.polygons:
    p.use_smooth = True
v_obj = bpy.data.objects.new("LathedVase3D", vm)
scene.collection.objects.link(v_obj)
v_obj.data.materials.append(mat_vase)
v_obj.data.materials.append(mat_vase_in)
v_obj.parent = root

# 2. EXACT Step 3 6 flowers skinned — EVERY petal steals its exact real PNG texture via UVs!
fallback_hexes = {
    "yellow": "#E8BF18",
    "burgundy": "#5B0A26",
    "pink": "#E695B8",
    "red": "#A8130A",
    "white": "#E6E2D8",
    "peach": "#E5B092",
}
mat_stem = make_surface_material("StemGreen", "#4B6328", roughness=0.62, noise_variation=0.05)
mat_calyx = make_surface_material("CalyxGreen", "#4C6728", roughness=0.68, noise_variation=0.04)

flower_objs = []
for idx, f in enumerate(cfg["flowers"]):
    fx, fy, fz = f["world_xyz"]
    rx, ry, rz = f["rot_xyz_deg"]
    rot_m = Euler((math.radians(rx), math.radians(ry), math.radians(rz)), 'XYZ').to_matrix()
    fmat = make_stolen_png_material(f"StolenPetal_{f['name']}", fallback_hexes[f["name"]], roughness=0.56)

    head = build_layered_radial_flower(
        name=f"Flower_{f['name']}",
        outer_radius=f["outer_r"],
        center_radius_x=f["c_rx"],
        center_radius_y=f["c_ry"],
        center_height=0.009,
        petal_hex=fallback_hexes[f["name"]],
        mat_petal=fmat,
        mat_center=fmat,
        seed=500 + idx,
    )
    head.location = Vector((fx, fy, fz))
    head.rotation_euler = (math.radians(rx), math.radians(ry), math.radians(rz))
    head.parent = root
    flower_objs.append(head)

    # Green calyx back dome
    bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=f["c_rx"] * 0.92, location=(0.0, 0.0, -0.020))
    calyx = bpy.context.active_object
    calyx.name = f"Calyx_{idx}"
    calyx.scale = (1.0, 1.0, 0.68)
    for p in calyx.data.polygons:
        p.use_smooth = True
    calyx.data.materials.append(mat_calyx)
    calyx.parent = head

    # Exact Step 3 curved stem spline
    mouth_z = z_top - 0.14
    sx_b = cx + (fx - cx) * 0.24
    sy_b = fy * 0.20
    stem_pts = [
        (sx_b, sy_b, mouth_z),
        (sx_b + (fx - sx_b) * 0.35, sy_b + (fy - sy_b) * 0.35, mouth_z + (fz - mouth_z) * 0.35),
        (sx_b + (fx - sx_b) * 0.72, sy_b + (fy - sy_b) * 0.72 + 0.018, mouth_z + (fz - mouth_z) * 0.72),
        tuple(Vector((fx, fy, fz)) + (rot_m @ Vector((0.0, 0.0, -0.026)))),
    ]
    st = build_sweep_tube(f"Stem_{idx}", stem_pts, radius_start=0.0085, radius_end=0.0070, radial_segments=10, samples_per_seg=6, material=mat_stem)
    st.parent = root

# Apply exact world-space orthographic UV projection onto the vase + EVERY flower petal!
bpy.context.view_layer.update()
project_ortho_uvs(v_obj)
for fo in flower_objs:
    project_ortho_uvs(fo)

# EXACT locked orthographic camera matching Step 3 wireframe & ref.png aspect
cam_data = bpy.data.cameras.new("LockedOrthoCam")
cam_data.type = 'ORTHO'
cam_data.sensor_fit = 'VERTICAL'
cam_data.ortho_scale = world_h
cam_obj = bpy.data.objects.new("LockedOrthoCam", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

def aim(loc, target=(0.0, 0.0, world_h * 0.50)):
    cam_obj.location = Vector(loc)
    cam_obj.rotation_euler = (Vector(target) - cam_obj.location).to_track_quat('-Z', 'Y').to_euler()

aim((0.0, -4.0, world_h * 0.50))
bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))

# Render views matching exact ref aspect ratio
scene.render.resolution_x = 284
scene.render.resolution_y = 744
for fname, loc in [
    ("uv_000.png", (0.0, -4.0, world_h * 0.50)),
    ("uv_045.png", (2.8, -2.8, world_h * 0.56)),
    ("uv_090.png", (4.0, 0.0, world_h * 0.50)),
    ("uv_180.png", (0.0, 4.0, world_h * 0.50)),
]:
    aim(loc)
    scene.render.filepath = str(out_dir / fname)
    bpy.ops.render.render(write_still=True)

print("STOLEN_UV_DONE")
'''


def eval_color_diff(ref_white: np.ndarray, front_rgb: np.ndarray, out_dir: Path) -> dict:
    ref_rs = np.array(Image.fromarray(ref_white, "RGB").resize((front_rgb.shape[1], front_rgb.shape[0]), Image.Resampling.LANCZOS))
    ref_fg = np.linalg.norm(255.0 - ref_rs.astype(np.float32), axis=2) > 16.0
    ren_fg = np.linalg.norm(255.0 - front_rgb.astype(np.float32), axis=2) > 16.0
    overlap = np.logical_and(ref_fg, ren_fg)
    union = np.logical_or(ref_fg, ren_fg)

    de_map = np.linalg.norm(srgb_to_lab(ref_rs) - srgb_to_lab(front_rgb), axis=-1)
    norm = np.clip(de_map / 25.0, 0.0, 1.0)
    r = np.clip(norm * 2.0, 0.0, 1.0)
    g = np.clip(1.0 - np.abs(norm - 0.5) * 2.0, 0.0, 1.0)
    b = np.clip(1.0 - norm * 2.0, 0.0, 1.0)
    Image.fromarray((np.stack([r, g, b], axis=-1) * 255).astype(np.uint8), "RGB").save(out_dir / "uv_diff_heatmap.png")

    return {
        "mean_delta_e_all": round(float(de_map.mean()), 2),
        "overlap_fg_mean_delta_e": round(float(de_map[overlap].mean()), 2) if np.any(overlap) else 100.0,
        "pct_all_de_le_3": round(float(np.mean(de_map <= 3.0) * 100.0), 2),
        "pct_overlap_de_le_5": round(float(np.mean(de_map[overlap] <= 5.0) * 100.0), 2) if np.any(overlap) else 0.0,
        "mask_iou": round(float(overlap.sum() / max(1, union.sum())), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Steal exact PNG texture per petal onto locked Step 3 wireframe.")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--wire-config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_white_p = out_dir / "ref_white.png"
    ref_white = extract_clean_ref_white(args.reference, ref_white_p)

    blend_out = out_dir / "flower_vase_stolen_uv.blend"
    repo_root = Path(__file__).resolve().parents[4]
    code = (
        BLENDER_STOLEN_UV_SCRIPT
        .replace("{repo_root}", str(repo_root))
        .replace("{cfg_json}", str(args.wire_config.resolve()))
        .replace("{ref_white_path}", str(ref_white_p.resolve()))
        .replace("{out_dir}", str(out_dir.resolve()))
        .replace("{blend_out}", str(blend_out.resolve()))
    )
    with tempfile.NamedTemporaryFile("w", suffix="_stolen_uv.py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        tmp_p = Path(tmp.name)
    try:
        subprocess.run([DEFAULT_BLENDER, "--background", "--python", str(tmp_p)], check=True)
    finally:
        tmp_p.unlink(missing_ok=True)

    front_rgb = np.array(Image.open(out_dir / "uv_000.png").convert("RGB"))
    m = eval_color_diff(ref_white, front_rgb, out_dir)
    (out_dir / "stolen_uv_metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(f"STOLEN UV METRICS: IoU={m['mask_iou']} | mean_dE={m['mean_delta_e_all']} | fg_dE={m['overlap_fg_mean_delta_e']} | dE<=3={m['pct_all_de_le_3']}%")

    tw, th = 290, 560
    panels = [
        ("1. ORIGINAL PNG", ref_white_p),
        ("2. STEP 3 WIREFRAME 000°", args.wire_config.parent / "wire_000.png"),
        (f"3. STOLEN UV 000° (IoU={m['mask_iou']:.3f})", out_dir / "uv_000.png"),
        ("4. STOLEN UV 045° 3/4", out_dir / "uv_045.png"),
        ("5. STOLEN UV 090° SIDE", out_dir / "uv_090.png"),
        (f"6. DIFF HEATMAP (dE={m['mean_delta_e_all']:.1f})", out_dir / "uv_diff_heatmap.png"),
    ]
    sheet = Image.new("RGB", (tw * len(panels), th), (255, 255, 255))
    sd = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for i, (label, path) in enumerate(panels):
        im = Image.open(path).convert("RGB")
        sc = min((tw - 14) / im.width, (th - 46) / im.height)
        nw, nh = max(1, int(im.width * sc)), max(1, int(im.height * sc))
        res = im.resize((nw, nh), Image.Resampling.LANCZOS)
        sheet.paste(res, (i * tw + (tw - nw) // 2, 34 + (th - 42 - nh) // 2))
        sd.rectangle([i * tw, 0, (i + 1) * tw, 30], fill=(22, 26, 32))
        sd.text((i * tw + 8, 9), label, fill=(246, 248, 252), font=font)
    sheet_p = out_dir / "stolen_uv_comparison_sheet.png"
    sheet.save(sheet_p)
    print(f"SAVED: {blend_out} | {sheet_p}")


if __name__ == "__main__":
    main()
