#!/usr/bin/env python3
"""Step 3 — Build a PURE 3D LINE-STRUCTURE (wireframe/edges only) Blender scene.

Constructs ONLY crisp 3D edge lines (zero solid filled surfaces, zero colors/materials)
deduced from the 72 Step 2 sketches:
  - Vase 3D wireframe cage (latitudes, meridians, flared lip, hollow inner mouth ring)
  - 6 tilted 3D flower wireframe cages (center ovals, floret rings, curved petal outlines, calyx spokes)
  - 6 curved 3D stem splines connecting each calyx back down into the hollow vase mouth

Saves `flower_vase_wireframe.blend` and renders a clean 4-view proof (`0°, 45°, 90°, 180°`).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEFAULT_BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"


def load_ref_mask(ref_path: Path, bg_tol: int = 20) -> np.ndarray:
    arr = np.array(Image.open(ref_path).convert("RGBA"))
    alpha = arr[:, :, 3]
    if np.mean(alpha < 245) > 0.05:
        return alpha > 128
    rgb_i = arr[:, :, :3].astype(np.int16)
    border = np.concatenate([rgb_i[0], rgb_i[-1], rgb_i[:, 0], rgb_i[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    return np.linalg.norm(rgb_i - bg, axis=2) > bg_tol


def gauss_smooth_1d(vals: list[float], sigma: float = 2.6) -> list[float]:
    a = np.array(vals, dtype=np.float32)
    rad = max(1, int(round(sigma * 3)))
    kx = np.arange(-rad, rad + 1, dtype=np.float32)
    k = np.exp(-0.5 * (kx / sigma) ** 2)
    k /= k.sum()
    padded = np.pad(a, rad, mode="edge")
    return [float(np.dot(padded[i : i + len(k)], k)) for i in range(len(a))]


def extract_vase_zr(fg: np.ndarray, total_h: float = 2.0, y_top_px: int = 174) -> tuple[float, float, list[list[float]]]:
    rh, rw = fg.shape
    world_w = total_h * (rw / float(rh))
    ys, ls, rs = [], [], []
    for y in range(y_top_px, rh):
        xs = np.where(fg[y])[0]
        if len(xs) >= 4:
            ys.append(float(y))
            ls.append(float(xs[0]))
            rs.append(float(xs[-1] + 1))
    sl = gauss_smooth_1d(ls, 2.6)
    sr = gauss_smooth_1d(rs, 2.6)
    cxs = [0.5 * (l + r) for l, r in zip(sl, sr)]
    cx_px = float(np.median(cxs))
    cx_w = (cx_px / float(rw) - 0.5) * world_w
    # Sample 24 clean latitude rings from bottom to rim
    idxs = np.linspace(len(ys) - 1, 0, 24).astype(int)
    profile = []
    for i in idxs:
        z = (1.0 - ys[i] / float(rh)) * total_h
        r = 0.5 * (sr[i] - sl[i]) / float(rw) * world_w
        profile.append([round(z, 5), round(max(0.015, r), 5)])
    return cx_w, world_w, profile


BLENDER_WIRE_SCRIPT = r'''
import bpy
import bmesh
import json
import math
from mathutils import Vector, Matrix, Euler
from pathlib import Path

cfg = json.loads(Path(r"{cfg_json}").read_text(encoding="utf-8"))
out_dir = Path(r"{out_dir}")
blend_out = Path(r"{blend_out}")

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.view_settings.view_transform = 'Standard'
scene.view_settings.look = 'None'
scene.render.resolution_x = 420
scene.render.resolution_y = 760
scene.render.film_transparent = False
scene.render.use_freestyle = False

# Pure white world (#FFFFFF)
if scene.world is None:
    scene.world = bpy.data.worlds.new("PureWhiteWorld")
world = scene.world
if world.node_tree is None:
    world.use_nodes = True
bg = world.node_tree.nodes.get("Background")
bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
bg.inputs["Strength"].default_value = 1.0

# Crisp black ink wireframe material (pure emission so lines render jet-black & clean!)
mat_ink = bpy.data.materials.new("WireInkBlack")
if mat_ink.node_tree is None:
    mat_ink.use_nodes = True
nt = mat_ink.node_tree
nt.nodes.clear()
out_n = nt.nodes.new("ShaderNodeOutputMaterial")
em = nt.nodes.new("ShaderNodeEmission")
em.inputs["Color"].default_value = (0.04, 0.05, 0.07, 1.0)
em.inputs["Strength"].default_value = 1.0
nt.links.new(em.outputs["Emission"], out_n.inputs["Surface"])

root = bpy.data.objects.new("flower_vase_wireframe_3d", None)
scene.collection.objects.link(root)

# Helper: create a curve object rendered as a crisp thin 3D line tube (bevel_depth)
def add_polyline_curve(name, pts, bevel=0.0022, closed=False, parent=root):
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
    obj.data.materials.append(mat_ink)
    scene.collection.objects.link(obj)
    obj.parent = parent
    return obj

world_h = cfg["world_h"]
world_w = cfg["world_w"]
cx = cfg["vase_cx"]
profile = cfg["vase_profile_zr"]

# 1. VASE 3D WIREFRAME CAGE (24 latitude rings + 20 vertical meridian ribs + inner hollow mouth ring)
n_meridians = 20
for idx, (z, r) in enumerate(profile):
    ring = [(cx + math.cos(2 * math.pi * s / 36) * r, math.sin(2 * math.pi * s / 36) * r, z) for s in range(36)]
    add_polyline_curve(f"VaseLat_{idx}", ring, bevel=0.0018 if idx not in (0, len(profile)-1) else 0.0030, closed=True)

for m in range(n_meridians):
    ang = 2 * math.pi * m / n_meridians
    ca, sa = math.cos(ang), math.sin(ang)
    pts = [(cx + ca * r, sa * r, z) for z, r in profile]
    add_polyline_curve(f"VaseMer_{m}", pts, bevel=0.0016, closed=False)

# Hollow inner mouth ring
z_top, r_top = profile[-1]
r_in = max(0.02, r_top * 0.62)
in_ring = [(cx + math.cos(2 * math.pi * s / 28) * r_in, math.sin(2 * math.pi * s / 28) * r_in, z_top) for s in range(28)]
add_polyline_curve("VaseInnerMouthRing", in_ring, bevel=0.0024, closed=True)

# 2. 6 TRUE 3D FLOWER WIREFRAME CAGES + 6 CURVED 3D STEMS
for idx, f in enumerate(cfg["flowers"]):
    fx, fy, fz = f["world_xyz"]
    rx, ry, rz = [math.radians(a) for a in f["rot_xyz_deg"]]
    rot_m = Euler((rx, ry, rz), 'XYZ').to_matrix()
    center = Vector((fx, fy, fz))
    f_root = bpy.data.objects.new(f"FlowerWire_{f['name']}", None)
    f_root.location = center
    scene.collection.objects.link(f_root)
    f_root.parent = root

    def to_w(local_pt):
        return tuple(rot_m @ Vector(local_pt))

    outer_r = f["outer_r"]
    c_rx, c_ry = f["c_rx"], f["c_ry"]

    # Center oval + floret ring
    c_pts = [to_w((math.cos(2*math.pi*s/24)*c_rx, math.sin(2*math.pi*s/24)*c_ry, 0.006)) for s in range(24)]
    add_polyline_curve(f"Center_{idx}", c_pts, bevel=0.0026, closed=True, parent=f_root)
    h_pts = [to_w((math.cos(2*math.pi*s/24)*c_rx*1.24, math.sin(2*math.pi*s/24)*c_ry*1.24, 0.004)) for s in range(24)]
    add_polyline_curve(f"Halo_{idx}", h_pts, bevel=0.0017, closed=True, parent=f_root)

    # 18 outer curved 3D petals + 14 inner overlapping petals (pure outline curves!)
    for tier, (cnt, len_fac, wid_fac, droop, phase) in enumerate([(18, 1.0, 0.25, 0.028, 0.0), (14, 0.80, 0.22, 0.012, 137.508)]):
        for k in range(cnt):
            ang = math.radians(phase) + 2.0 * math.pi * k / cnt
            ca, sa = math.cos(ang), math.sin(ang)
            ln = outer_r * len_fac
            wd = outer_r * wid_fac
            l_pts, r_pts = [], []
            for s in range(6):
                u = s / 5.0
                r_u = c_rx * 0.95 + (ln - c_rx * 0.95) * u
                wf = (0.34 + 0.66 * (1 - (1 - u/0.7)**1.5)) if u <= 0.7 else math.sqrt(max(0.0, 1 - ((u-0.7)/0.3)**2))
                hw = wd * 0.5 * wf
                zc = 0.012 * math.sin(u * math.pi) - (u ** 2.0) * droop
                lx, ly = r_u, -hw
                rx_, ry_ = r_u, hw
                l_pts.append(to_w((lx*ca - ly*sa, lx*sa + ly*ca, zc)))
                r_pts.append(to_w((rx_*ca - ry_*sa, rx_*sa + ry_*ca, zc)))
            poly = l_pts + list(reversed(r_pts))
            add_polyline_curve(f"Petal_{idx}_{tier}_{k}", poly, bevel=0.0014, closed=True, parent=f_root)

    # Green-calyx back dome wireframe ring + 6 sepal ribs
    cal_r = c_rx * 0.92
    cal_pts = [to_w((math.cos(2*math.pi*s/16)*cal_r, math.sin(2*math.pi*s/16)*cal_r, -0.022)) for s in range(16)]
    add_polyline_curve(f"CalyxRing_{idx}", cal_pts, bevel=0.0018, closed=True, parent=f_root)
    for k in range(6):
        a = 2 * math.pi * k / 6
        add_polyline_curve(
            f"CalyxRib_{idx}_{k}",
            [to_w((0.0, 0.0, -0.036)), to_w((math.cos(a)*cal_r, math.sin(a)*cal_r, -0.018))],
            bevel=0.0015,
            parent=f_root,
        )

    # Curved 3D stem polyline from flower back down into the hollow vase mouth
    mouth_z = z_top - 0.14
    sx_b = cx + (fx - cx) * 0.24
    sy_b = fy * 0.20
    stem_pts = [
        (sx_b, sy_b, mouth_z),
        (sx_b + (fx - sx_b) * 0.35, sy_b + (fy - sy_b) * 0.35, mouth_z + (fz - mouth_z) * 0.35),
        (sx_b + (fx - sx_b) * 0.72, sy_b + (fy - sy_b) * 0.72 + 0.018, mouth_z + (fz - mouth_z) * 0.72),
        tuple(center + (rot_m @ Vector((0.0, 0.0, -0.026)))),
    ]
    add_polyline_curve(f"Stem_{idx}", stem_pts, bevel=0.0038, closed=False, parent=root)

# Orthographic camera
cam_data = bpy.data.cameras.new("WireOrthoCam")
cam_data.type = 'ORTHO'
cam_data.sensor_fit = 'VERTICAL'
cam_data.ortho_scale = world_h * 1.06
cam_obj = bpy.data.objects.new("WireOrthoCam", cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

def aim(loc, target=(cx, 0.0, world_h * 0.50)):
    cam_obj.location = Vector(loc)
    cam_obj.rotation_euler = (Vector(target) - cam_obj.location).to_track_quat('-Z', 'Y').to_euler()

# Save wireframe .blend with front camera as default
aim((cx, -4.0, world_h * 0.50))
bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))

# Render 4 clean views
views = [
    ("wire_000.png", (cx, -4.0, world_h * 0.50)),
    ("wire_045.png", (cx + 2.8, -2.8, world_h * 0.56)),
    ("wire_090.png", (cx + 4.0, 0.0, world_h * 0.50)),
    ("wire_180.png", (cx, 4.0, world_h * 0.50)),
]
for fname, loc in views:
    aim(loc)
    scene.render.filepath = str(out_dir / fname)
    bpy.ops.render.render(write_still=True)

print("WIREFRAME_3D_DONE")
'''


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3: Build pure 3D wireframe/line-structure Blender scene.")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fg = load_ref_mask(args.reference)
    rh, rw = fg.shape
    cx, world_w, vase_profile = extract_vase_zr(fg, total_h=2.0, y_top_px=174)

    def px_to_w(px, py):
        return (px / float(rw) - 0.5) * world_w, (1.0 - py / float(rh)) * 2.0

    # 6 flowers placed in exact 3D matching the 72 Step 2 sketches
    f_raw = [
        ("burgundy", 107.0, 40.5,  0.095, (72.0, -16.0, -20.0), 0.132, 0.036, 0.031),
        ("red",      101.5, 86.0,  0.055, (78.0, -12.0, -14.0), 0.128, 0.034, 0.029),
        ("yellow",    76.5, 14.5, -0.015, (48.0,   4.0,  -4.0), 0.145, 0.044, 0.024),
        ("pink",      59.5, 53.0, -0.048, (74.0,  12.0,  14.0), 0.142, 0.039, 0.032),
        ("white",     68.0, 96.0, -0.078, (82.0,   8.0,   8.0), 0.124, 0.033, 0.030),
        ("peach",     73.5, 139.0,-0.098, (76.0,  10.0,  10.0), 0.130, 0.037, 0.029),
    ]
    flowers = []
    for name, px, py, wy, rot_deg, out_r, crx, cry in f_raw:
        wx, wz = px_to_w(px, py)
        flowers.append({
            "name": name,
            "world_xyz": [round(wx, 4), wy, round(wz, 4)],
            "rot_xyz_deg": list(rot_deg),
            "outer_r": out_r,
            "c_rx": crx,
            "c_ry": cry,
        })

    cfg = {
        "world_h": 2.0,
        "world_w": round(world_w, 5),
        "vase_cx": round(cx, 5),
        "vase_profile_zr": vase_profile,
        "flowers": flowers,
    }
    cfg_p = out_dir / "wireframe_config.json"
    cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    blend_out = out_dir / "flower_vase_wireframe.blend"

    code = (
        BLENDER_WIRE_SCRIPT
        .replace("{cfg_json}", str(cfg_p.resolve()))
        .replace("{out_dir}", str(out_dir.resolve()))
        .replace("{blend_out}", str(blend_out.resolve()))
    )
    with tempfile.NamedTemporaryFile("w", suffix="_wire3d.py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        tmp_p = Path(tmp.name)
    try:
        subprocess.run([DEFAULT_BLENDER, "--background", "--python", str(tmp_p)], check=True)
    finally:
        tmp_p.unlink(missing_ok=True)

    # Stitch 4-view line-structure sheet
    tw, th = 320, 620
    sheet = Image.new("RGB", (tw * 4, th), (255, 255, 255))
    sd = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for i, (label, fname) in enumerate([
        ("BLENDER 3D LINES: 000° FRONT", "wire_000.png"),
        ("BLENDER 3D LINES: 045° 3/4", "wire_045.png"),
        ("BLENDER 3D LINES: 090° SIDE", "wire_090.png"),
        ("BLENDER 3D LINES: 180° BACK", "wire_180.png"),
    ]):
        im = Image.open(out_dir / fname).convert("RGB")
        sc = min((tw - 14) / im.width, (th - 46) / im.height)
        nw, nh = max(1, int(im.width * sc)), max(1, int(im.height * sc))
        res = im.resize((nw, nh), Image.Resampling.LANCZOS)
        sheet.paste(res, (i * tw + (tw - nw) // 2, 34 + (th - 42 - nh) // 2))
        sd.rectangle([i * tw, 0, (i + 1) * tw, 30], fill=(22, 26, 32))
        sd.text((i * tw + 10, 9), label, fill=(246, 248, 252), font=font)

    sheet_p = out_dir / "wireframe_4views.png"
    sheet.save(sheet_p)
    print(f"SAVED: {blend_out} | {sheet_p}")


if __name__ == "__main__":
    main()
