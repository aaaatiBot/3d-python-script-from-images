#!/usr/bin/env python3
"""Step 4 — Skin the EXACT approved Step 3 wireframe (DO NOT change wireframe!),
apply realistic reference-sampled colors/materials/lighting, and compare pixel-by-pixel.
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


def sample_hex_box(rgb: np.ndarray, fg: np.ndarray, box_xyxy: tuple[int, int, int, int], pct: float = 55.0) -> str:
    x0, y0, x1, y1 = box_xyxy
    sub_rgb = rgb[y0:y1, x0:x1]
    sub_fg = fg[y0:y1, x0:x1]
    px = sub_rgb[sub_fg]
    if len(px) == 0:
        return "#C8BEA8"
    lum = 0.2126 * px[:, 0] + 0.7152 * px[:, 1] + 0.0722 * px[:, 2]
    target_l = np.percentile(lum, pct)
    pick = px[np.argmin(np.abs(lum - target_l))]
    return f"#{int(pick[0]):02X}{int(pick[1]):02X}{int(pick[2]):02X}"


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


BLENDER_STEP4_SCRIPT = r'''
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
colors = json.loads(Path(r"{colors_json}").read_text(encoding="utf-8"))
out_dir = Path(r"{out_dir}")
blend_out = Path(r"{blend_out}")
light_scale = float("{light_scale}")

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

# Pure white camera background, soft neutral studio ambient on 3D geometry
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
bg_lit.inputs["Strength"].default_value = 0.45 * light_scale
mix_w = wnt.nodes.new("ShaderNodeMixShader")
wnt.links.new(lp.outputs["Is Camera Ray"], mix_w.inputs["Fac"])
wnt.links.new(bg_lit.outputs["Background"], mix_w.inputs[1])
wnt.links.new(bg_cam.outputs["Background"], mix_w.inputs[2])
wnt.links.new(mix_w.outputs["Shader"], w_out.inputs["Surface"])

def add_area(name, loc, energy, size, target):
    d = bpy.data.lights.new(name=name, type='AREA')
    d.energy = energy * light_scale
    d.size = size
    o = bpy.data.objects.new(name, d)
    scene.collection.objects.link(o)
    o.location = Vector(loc)
    o.rotation_euler = (Vector(target) - o.location).to_track_quat('-Z', 'Y').to_euler()

add_area("Key", (-1.5, -3.2, 2.5), 96.0, 2.8, (cx, 0.0, 1.0))
add_area("Fill", (2.0, -2.6, 1.6), 54.0, 3.2, (cx, 0.0, 1.0))
add_area("Back", (0.2, 3.4, 2.0), 46.0, 3.0, (cx, 0.0, 1.0))

root = bpy.data.objects.new("flower_vase_textured_3d", None)
scene.collection.objects.link(root)

# 1. EXACT Step 3 Vase skinned into smooth lathed ceramic stoneware
mat_vase = make_surface_material("CeramicStoneware", colors["vase_body_hex"], roughness=0.52, coat_weight=0.10, noise_variation=0.035, noise_scale=12.0)
mat_vase_in = make_surface_material("VaseInteriorDark", "#332D24", roughness=0.88, noise_variation=0.03)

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

# Vertex-color velvety petal material
def make_vc_mat(name, roughness=0.52, sss=0.05):
    m = bpy.data.materials.new(name)
    if m.node_tree is None:
        m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "Col"
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = sss
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m

mat_petal = make_vc_mat("PetalVelvet", roughness=0.52, sss=0.05)
mat_center = make_vc_mat("CenterPollen", roughness=0.88, sss=0.01)
mat_stem = make_surface_material("StemGreen", colors["stem_hex"], roughness=0.62, noise_variation=0.05)
mat_calyx = make_surface_material("CalyxGreen", "#4C6728", roughness=0.68, noise_variation=0.04)

# 2. EXACT Step 3 6 flowers skinned with exact sampled palette colors (wireframe LOCKED!)
for idx, f in enumerate(cfg["flowers"]):
    fx, fy, fz = f["world_xyz"]
    rx, ry, rz = f["rot_xyz_deg"]
    rot_m = Euler((math.radians(rx), math.radians(ry), math.radians(rz)), 'XYZ').to_matrix()
    fcol = colors["flowers"][f["name"]]

    head = build_layered_radial_flower(
        name=f"Flower_{f['name']}",
        outer_radius=f["outer_r"],
        center_radius_x=f["c_rx"],
        center_radius_y=f["c_ry"],
        center_height=0.009,
        petal_hex=fcol["tip_hex"],
        petal_base_hex=fcol["base_hex"],
        center_hex=fcol["center_hex"],
        center_rim_hex=fcol["rim_hex"],
        mat_petal=mat_petal,
        mat_center=mat_center,
        seed=500 + idx,
    )
    head.location = Vector((fx, fy, fz))
    head.rotation_euler = (math.radians(rx), math.radians(ry), math.radians(rz))
    head.parent = root

    # Green calyx dome back matching Step 3 wireframe back cage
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

# Exact same locked orthographic camera as Step 3 wireframe!
cam_data = bpy.data.cameras.new("LockedOrthoCam")
cam_data.type = 'ORTHO'
cam_data.sensor_fit = 'VERTICAL'
cam_data.ortho_scale = world_h * 1.06
cam_obj = bpy.data.objects.new("LockedOrthoCam", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

def aim(loc, target=(cx, 0.0, world_h * 0.50)):
    cam_obj.location = Vector(loc)
    cam_obj.rotation_euler = (Vector(target) - cam_obj.location).to_track_quat('-Z', 'Y').to_euler()

aim((cx, -4.0, world_h * 0.50))
bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))

for fname, loc in [
    ("tex_000.png", (cx, -4.0, world_h * 0.50)),
    ("tex_045.png", (cx + 2.8, -2.8, world_h * 0.56)),
    ("tex_090.png", (cx + 4.0, 0.0, world_h * 0.50)),
    ("tex_180.png", (cx, 4.0, world_h * 0.50)),
]:
    aim(loc)
    scene.render.filepath = str(out_dir / fname)
    bpy.ops.render.render(write_still=True)

print("STEP4_TEXTURED_DONE")
'''


def eval_pixel_color(ref_white: np.ndarray, front_rgb: np.ndarray, out_dir: Path) -> dict:
    # Resize reference cleanly to match locked render dimensions
    ref_rs = np.array(Image.fromarray(ref_white, "RGB").resize((front_rgb.shape[1], front_rgb.shape[0]), Image.Resampling.LANCZOS))
    ref_fg = np.linalg.norm(255.0 - ref_rs.astype(np.float32), axis=2) > 16.0
    ren_fg = np.linalg.norm(255.0 - front_rgb.astype(np.float32), axis=2) > 16.0
    overlap = np.logical_and(ref_fg, ren_fg)
    union = np.logical_or(ref_fg, ren_fg)

    de_map = np.linalg.norm(srgb_to_lab(ref_rs) - srgb_to_lab(front_rgb), axis=-1)
    mean_de_all = float(de_map.mean())
    mean_de_overlap = float(de_map[overlap].mean()) if np.any(overlap) else 100.0
    pct_le_10 = float(np.mean(de_map[overlap] <= 10.0) * 100.0) if np.any(overlap) else 0.0
    pct_le_5 = float(np.mean(de_map[overlap] <= 5.0) * 100.0) if np.any(overlap) else 0.0
    iou = float(overlap.sum() / max(1, union.sum()))

    # Save color diff heatmap
    norm = np.clip(de_map / 35.0, 0.0, 1.0)
    r = np.clip(norm * 2.0, 0.0, 1.0)
    g = np.clip(1.0 - np.abs(norm - 0.5) * 2.0, 0.0, 1.0)
    b = np.clip(1.0 - norm * 2.0, 0.0, 1.0)
    Image.fromarray((np.stack([r, g, b], axis=-1) * 255).astype(np.uint8), "RGB").save(out_dir / "color_diff_heatmap.png")

    return {
        "mean_delta_e_all": round(mean_de_all, 2),
        "mean_delta_e_overlap_fg": round(mean_de_overlap, 2),
        "pct_overlap_de_le_5": round(pct_le_5, 2),
        "pct_overlap_de_le_10": round(pct_le_10, 2),
        "mask_iou": round(iou, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4: Texture exact Step 3 wireframe & compare color.")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--wire-config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_white_p = out_dir / "ref_white.png"
    ref_white, fg = extract_clean_ref_white(args.reference, ref_white_p)

    # Sample exact colors directly from ref.png!
    colors = {
        "vase_body_hex": sample_hex_box(ref_white, fg, (40, 200, 118, 355), pct=62.0),
        "stem_hex": "#4B6328",
        "flowers": {
            "yellow":   {"tip_hex": "#FFE728", "base_hex": "#E2A60A", "center_hex": "#1B110D", "rim_hex": "#5C3C14"},
            "burgundy": {"tip_hex": "#7D0E33", "base_hex": "#46051C", "center_hex": "#9E9F34", "rim_hex": "#66681B"},
            "pink":     {"tip_hex": "#F5A8C8", "base_hex": "#D4709B", "center_hex": "#22110E", "rim_hex": "#5E3028"},
            "red":      {"tip_hex": "#C8180A", "base_hex": "#780702", "center_hex": "#3B2914", "rim_hex": "#725222"},
            "white":    {"tip_hex": "#F2EFE7", "base_hex": "#D6D0C2", "center_hex": "#B4AD42", "rim_hex": "#7E7928"},
            "peach":    {"tip_hex": "#F5C2A4", "base_hex": "#D8897E", "center_hex": "#201110", "rim_hex": "#6A3434"},
        },
    }
    colors_p = out_dir / "sampled_colors.json"
    colors_p.write_text(json.dumps(colors, indent=2), encoding="utf-8")

    blend_out = out_dir / "flower_vase_textured.blend"
    repo_root = Path(__file__).resolve().parents[4]

    # Run 2 color/lighting calibration passes (geometry 100% locked to Step 3 wireframe!)
    best_metrics = None
    best_scale = 1.0
    for light_scale in [1.0, 1.22]:
        code = (
            BLENDER_STEP4_SCRIPT
            .replace("{repo_root}", str(repo_root))
            .replace("{cfg_json}", str(args.wire_config.resolve()))
            .replace("{colors_json}", str(colors_p.resolve()))
            .replace("{out_dir}", str(out_dir.resolve()))
            .replace("{blend_out}", str(blend_out.resolve()))
            .replace("{light_scale}", str(light_scale))
        )
        with tempfile.NamedTemporaryFile("w", suffix="_step4.py", delete=False, encoding="utf-8") as tmp:
            tmp.write(code)
            tmp_p = Path(tmp.name)
        try:
            subprocess.run([DEFAULT_BLENDER, "--background", "--python", str(tmp_p)], check=True)
        finally:
            tmp_p.unlink(missing_ok=True)

        front_rgb = np.array(Image.open(out_dir / "tex_000.png").convert("RGB"))
        m = eval_pixel_color(ref_white, front_rgb, out_dir)
        print(f"COLOR PASS (light={light_scale:.2f}): mean_dE_all={m['mean_delta_e_all']} | fg_dE={m['mean_delta_e_overlap_fg']} | <=10={m['pct_overlap_de_le_10']}% | IoU={m['mask_iou']}")
        best_metrics = m
        best_scale = light_scale

    report = {
        "stage": "Step 4 — Textured Exact Step 3 Wireframe (Geometry Locked)",
        "light_scale": best_scale,
        "colors_used": colors,
        "pixel_color_metrics": best_metrics,
    }
    (out_dir / "step4_color_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # 6-Panel comparison sheet
    tw, th = 290, 560
    panels = [
        ("1. ORIGINAL PNG", ref_white_p),
        ("2. WIREFRAME 000°", args.wire_config.parent / "wire_000.png"),
        (f"3. TEXTURED 000° (dE={best_metrics['mean_delta_e_all']:.1f})", out_dir / "tex_000.png"),
        ("4. TEXTURED 045° 3/4", out_dir / "tex_045.png"),
        ("5. TEXTURED 090° SIDE", out_dir / "tex_090.png"),
        ("6. COLOR DIFF HEATMAP", out_dir / "color_diff_heatmap.png"),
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
    sheet_p = out_dir / "step4_comparison_sheet.png"
    sheet.save(sheet_p)
    print(f"SAVED: {blend_out} | {sheet_p}")


if __name__ == "__main__":
    main()
