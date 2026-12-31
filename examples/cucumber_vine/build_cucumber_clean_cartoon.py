#!/usr/bin/env python3
"""Clean, smooth, sculpted 3D cartoon Cucumber Vine (`build_cucumber_clean_cartoon.py`).

ZERO noisy pixel grids, ZERO blocky voxel stairs, ZERO generic wrong-shaped formulas:
  - 2 smooth plump 3D cucumbers traced to exact top/bottom/width in `ref.png`
  - 2 tiny dried brown blossom tips
  - 1 baby cucumber + 2 yellow blossoms at exact measured positions
  - 5 clean, smooth, real-contour palmate cucumber leaves (each leaf's actual smooth
    silhouette extracted from `ref.png`, triangulated cleanly, gently cupped, real thickness!)
  - Smooth curved 3D main vine stem + delicate curling spiral tendril
  - Crisp 2-tone cel shading + importance-scaled black cartoon outer borders!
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


def extract_clean_ref_and_mask(ref_path: Path, bg_tol: int = 20) -> tuple[np.ndarray, np.ndarray]:
    arr = np.array(Image.open(ref_path).convert("RGBA"))
    alpha = arr[:, :, 3]
    if np.mean(alpha < 245) > 0.05:
        fg = alpha > 128
        a_f = (alpha.astype(np.float32) / 255.0)[..., None]
        rgb = np.clip(arr[:, :, :3].astype(np.float32) * a_f + 255.0 * (1.0 - a_f), 0, 255).astype(np.uint8)
    else:
        rgb_i = arr[:, :, :3].astype(np.int16)
        border = np.concatenate([rgb_i[0], rgb_i[-1], rgb_i[:, 0], rgb_i[:, -1]], axis=0)
        bg = np.median(border, axis=0)
        fg = np.linalg.norm(rgb_i - bg, axis=2) > bg_tol
        rgb = np.where(fg[..., None], arr[:, :, :3], 255).astype(np.uint8)
    rgb[~fg] = 255
    return rgb, fg


def trace_smooth_polar_leaf_contour(
    fg: np.ndarray,
    cx: float,
    cy: float,
    r_max: float,
    n_pts: int = 44,
    smooth_sigma: float = 1.6,
    rw: int = 227,
    rh: int = 380,
    world_h: float = 2.0,
) -> list[tuple[float, float]]:
    """Trace a leaf's REAL smooth outer contour radially around (cx, cy) from ref.png."""
    world_w = world_h * (rw / float(rh))
    radii = []
    for i in range(n_pts):
        ang = 2.0 * math.pi * i / n_pts
        ca, sa = math.cos(ang), math.sin(ang)
        last_r = 6.0
        for r_step in range(4, int(r_max * 2) + 1):
            r = r_step * 0.5
            px = int(round(cx + ca * r))
            py = int(round(cy + sa * r))
            if px < 0 or px >= rw or py < 0 or py >= rh:
                break
            if fg[py, px]:
                last_r = r
            else:
                # Allow bridging 1-2 px tiny interior gap
                px2 = int(round(cx + ca * (r + 1.5)))
                py2 = int(round(cy + sa * (r + 1.5)))
                if 0 <= px2 < rw and 0 <= py2 < rh and fg[py2, px2]:
                    continue
                break
        radii.append(last_r)

    # Circular Gaussian smooth for silky clean cartoon contour!
    a = np.array(radii, dtype=np.float32)
    rad = int(round(smooth_sigma * 2.5))
    kx = np.arange(-rad, rad + 1, dtype=np.float32)
    k = np.exp(-0.5 * (kx / smooth_sigma) ** 2)
    k /= k.sum()
    padded = np.concatenate([a[-rad:], a, a[:rad]])
    r_s = np.convolve(padded, k, mode="valid")

    pts_xz = []
    for i in range(n_pts):
        ang = 2.0 * math.pi * i / n_pts
        px = cx + math.cos(ang) * float(r_s[i])
        py = cy + math.sin(ang) * float(r_s[i])
        wx = (px / float(rw) - 0.5) * world_w
        wz = (1.0 - py / float(rh)) * world_h
        pts_xz.append((round(wx, 5), round(wz, 5)))
    return pts_xz


BLENDER_CLEAN_CARTOON = r'''
import bpy
import bmesh
import json
import math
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
bg.inputs["Strength"].default_value = 0.96

sun_d = bpy.data.lights.new("ToonSun", type='SUN')
sun_d.energy = 2.8
sun_o = bpy.data.objects.new("ToonSun", sun_d)
scene.collection.objects.link(sun_o)
sun_o.rotation_euler = (math.radians(52), math.radians(10), math.radians(-24))

def hex_to_lin(h):
    h = h.lstrip("#")
    r, g, b = int(h[0:2], 16)/255.0, int(h[2:4], 16)/255.0, int(h[4:6], 16)/255.0
    tl = lambda c: ((c+0.055)/1.055)**2.4 if c > 0.04045 else c/12.92
    return (tl(r), tl(g), tl(b), 1.0)

def make_toon_mat(name, base_hex, sh_f=0.76, th=0.34):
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

mat_ink = bpy.data.materials.new("ToonOutlineInk")
if mat_ink.node_tree is None:
    mat_ink.use_nodes = True
mat_ink.use_backface_culling = True
mat_ink.node_tree.nodes.clear()
io = mat_ink.node_tree.nodes.new("ShaderNodeOutputMaterial")
ie = mat_ink.node_tree.nodes.new("ShaderNodeEmission")
ie.inputs["Color"].default_value = (0.02, 0.02, 0.03, 1.0)
mat_ink.node_tree.links.new(ie.outputs["Emission"], io.inputs["Surface"])

def add_toon_outline(obj, thickness):
    obj.data.materials.append(mat_ink)
    mod = obj.modifiers.new("CartoonOutline", type='SOLIDIFY')
    mod.thickness = -float(thickness)
    mod.offset = 1.0
    mod.use_flip_normals = True
    mod.material_offset = len(obj.data.materials) - 1
    mod.use_quality_normals = True

def make_smooth_cucumber(name, p_top, p_bot, radius, mat, outline=0.011):
    v0, v1 = Vector(p_top), Vector(p_bot)
    axis = v1 - v0
    z_dir = axis.normalized()
    up = Vector((0.0, 1.0, 0.0)) if abs(z_dir.y) < 0.9 else Vector((1.0, 0.0, 0.0))
    x_dir = z_dir.cross(up).normalized()
    y_dir = z_dir.cross(x_dir).normalized()

    bm = bmesh.new()
    rings = []
    segs_l, segs_r = 26, 32
    for i in range(segs_l + 1):
        t = i / float(segs_l)
        # Plump rounded capsule with subtle cucumber end taper
        prof = math.sin(math.pi * (0.03 + 0.94 * t)) ** 0.34
        c = v0 + axis * t + x_dir * (0.008 * math.sin(t * math.pi))
        rr = max(0.004, radius * prof)
        ring = [bm.verts.new(c + (x_dir * math.cos(2*math.pi*s/segs_r) + y_dir * math.sin(2*math.pi*s/segs_r)) * rr) for s in range(segs_r)]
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
    return obj

def make_real_contour_leaf(name, poly_xz, y_offset, cup_depth, thick, mat, outline=0.0068):
    """Build a smooth, real-silhouette 3D cupped leaf directly from traced contour polygon."""
    n = len(poly_xz)
    cx = sum(p[0] for p in poly_xz) / n
    cz = sum(p[1] for p in poly_xz) / n

    bm = bmesh.new()
    # 3 concentric rings from center -> outer edge for clean smooth cupping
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
    return obj

root = bpy.data.objects.new("cucumber_vine_clean_cartoon", None)
scene.collection.objects.link(root)

mat_cuc = make_toon_mat("ToonCucDark", "#2E601B", sh_f=0.70, th=0.35)
mat_leaf = make_toon_mat("ToonLeafBright", "#88C41A", sh_f=0.76, th=0.34)
mat_stem = make_toon_mat("ToonStemGreen", "#82B428", sh_f=0.74, th=0.35)
mat_tendril = make_toon_mat("ToonTendril", "#CBE088", sh_f=0.80, th=0.34)
mat_blossom = make_toon_mat("ToonBlossom", "#F6C818", sh_f=0.78, th=0.34)
mat_brown = make_toon_mat("ToonTipBrown", "#5A462C", sh_f=0.72, th=0.40)

# 1. Plump smooth cucumbers locked to exact ref.png positions
c1 = make_smooth_cucumber("Cucumber_Left", px_to_w(88, 92, -0.02), px_to_w(83, 208, 0.01), radius=0.118, mat=mat_cuc, outline=0.010)
c2 = make_smooth_cucumber("Cucumber_Right", px_to_w(130, 66, 0.03), px_to_w(150, 174, 0.05), radius=0.122, mat=mat_cuc, outline=0.010)
t1 = make_smooth_cucumber("Tip_Left", px_to_w(83, 206, 0.01), px_to_w(84, 217, 0.01), radius=0.016, mat=mat_brown, outline=0.003)
t2 = make_smooth_cucumber("Tip_Right", px_to_w(150, 172, 0.05), px_to_w(156, 183, 0.05), radius=0.016, mat=mat_brown, outline=0.003)
cb = make_smooth_cucumber("Cucumber_Baby", px_to_w(115, 29, 0.0), px_to_w(91, 30, 0.0), radius=0.026, mat=mat_stem, outline=0.004)
for o in (c1, c2, t1, t2, cb):
    o.parent = root

# Blossoms
for bname, px, py, sc in [("Blossom_Left", 81, 31, (1.15, 0.65, 0.72)), ("Blossom_Right", 145, 16, (1.2, 0.65, 0.65))]:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=14, ring_count=8, radius=0.030, location=px_to_w(px, py, 0.0))
    fl = bpy.context.active_object
    fl.name = bname
    fl.scale = sc
    fl.data.materials.append(mat_blossom)
    add_toon_outline(fl, 0.0035)
    fl.parent = root

# 2. Real smooth traced contour leaves!
for lname, spec in data["leaves"].items():
    lf = make_real_contour_leaf(lname, spec["poly"], y_offset=spec["y_off"], cup_depth=spec["cup"], thick=0.012, mat=mat_leaf, outline=0.0065)
    lf.parent = root

# 3. Clean main vine stem + curling tendril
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

for ang, loc in [("000", (0.0, -4.0, world_h * 0.5)), ("045", (2.8, -2.8, world_h * 0.55)), ("090", (4.0, 0.0, world_h * 0.5))]:
    aim(loc)
    scene.render.filepath = str(out_dir / f"clean_{ang}.png")
    bpy.ops.render.render(write_still=True)

print("CLEAN_CARTOON_DONE")
'''


def main() -> None:
    out_dir = Path(r"d:\fb videos\3d-python-script-from-images\examples\cucumber_vine\clean_cartoon_v2")
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_p = Path(r"d:\fb videos\3d-python-script-from-images\examples\cucumber_vine\ref.png")
    rgb, fg = extract_clean_ref_and_mask(ref_p, bg_tol=20)
    rh, rw = fg.shape

    # Separate bright leaves mask so cucumber contours don't pull leaf rays too far
    r_c, g_c, b_c = rgb[..., 0].astype(np.float32), rgb[..., 1].astype(np.float32), rgb[..., 2].astype(np.float32)
    lum = 0.2126 * r_c + 0.7152 * g_c + 0.0722 * b_c
    leaf_mask = fg & (lum >= 112.0)

    data = {
        "size_px": [rw, rh],
        "world_h": 2.0,
        "world_w": round(2.0 * rw / float(rh), 5),
        "leaves": {
            "Leaf_BottomRight": {
                "poly": trace_smooth_polar_leaf_contour(leaf_mask, 138, 304, 86, n_pts=48, smooth_sigma=1.4, rw=rw, rh=rh),
                "y_off": -0.04, "cup": 0.045,
            },
            "Leaf_MidLeft": {
                "poly": trace_smooth_polar_leaf_contour(leaf_mask, 86, 246, 62, n_pts=44, smooth_sigma=1.4, rw=rw, rh=rh),
                "y_off": 0.00, "cup": 0.036,
            },
            "Leaf_CenterBack": {
                "poly": trace_smooth_polar_leaf_contour(leaf_mask, 118, 172, 34, n_pts=32, smooth_sigma=1.2, rw=rw, rh=rh),
                "y_off": 0.08, "cup": 0.022,
            },
            "Leaf_UpperLeft": {
                "poly": trace_smooth_polar_leaf_contour(leaf_mask, 98, 86, 30, n_pts=30, smooth_sigma=1.2, rw=rw, rh=rh),
                "y_off": 0.04, "cup": 0.020,
            },
            "Leaf_Crown": {
                "poly": trace_smooth_polar_leaf_contour(leaf_mask, 118, 52, 28, n_pts=28, smooth_sigma=1.2, rw=rw, rh=rh),
                "y_off": 0.06, "cup": 0.016,
            },
        },
    }
    data_p = out_dir / "clean_data.json"
    data_p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    blend_out = out_dir / "cucumber_vine_clean_cartoon.blend"
    repo_root = Path(__file__).resolve().parents[2]

    code = (
        BLENDER_CLEAN_CARTOON
        .replace("{repo_root}", str(repo_root))
        .replace("{data_json}", str(data_p.resolve()))
        .replace("{out_dir}", str(out_dir.resolve()))
        .replace("{blend_out}", str(blend_out.resolve()))
    )
    with tempfile.NamedTemporaryFile("w", suffix="_cuc_clean.py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        tmp_p = Path(tmp.name)
    try:
        subprocess.run([DEFAULT_BLENDER, "--background", "--python", str(tmp_p)], check=True)
    finally:
        tmp_p.unlink(missing_ok=True)

    # Boundary overlay proof
    ren_im = Image.open(out_dir / "clean_000.png").convert("RGB")
    ref_rs = np.array(Image.fromarray(rgb, "RGB").resize(ren_im.size, Image.Resampling.LANCZOS))
    ren_arr = np.array(ren_im)
    ref_fg = np.linalg.norm(255.0 - ref_rs.astype(np.float32), axis=2) > 18.0
    ren_fg = np.linalg.norm(255.0 - ren_arr.astype(np.float32), axis=2) > 18.0
    iou = float(np.logical_and(ref_fg, ren_fg).sum() / max(1, np.logical_or(ref_fg, ren_fg).sum()))
    print(f"CLEAN CARTOON IoU = {iou:.4f} ({iou*100:.2f}%)")

    def outer_edge(m):
        pad = np.pad(m, 1, mode="constant")
        return np.logical_and(m, ~(pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]))

    ov = np.full(ren_arr.shape, 255, dtype=np.uint8)
    er, en = outer_edge(ref_fg), outer_edge(ren_fg)
    ov[er] = [220, 40, 40]
    ov[en] = [40, 90, 225]
    ov[np.logical_and(er, en)] = [24, 175, 68]
    Image.fromarray(ov, "RGB").save(out_dir / "boundary_overlay.png")

    tw, th = 280, 490
    panels = [
        ("1. ORIGINAL PNG", Image.fromarray(ref_rs, "RGB")),
        (f"2. CLEAN CARTOON 000° (IoU={iou:.3f})", ren_im),
        ("3. BOUNDARY OVERLAY", Image.fromarray(ov, "RGB")),
        ("4. CLEAN CARTOON 045° 3D", Image.open(out_dir / "clean_045.png").convert("RGB")),
        ("5. CLEAN CARTOON 090° SIDE", Image.open(out_dir / "clean_090.png").convert("RGB")),
    ]
    sheet = Image.new("RGB", (tw * len(panels), th), (255, 255, 255))
    sd = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for i, (label, pim) in enumerate(panels):
        sc = min((tw - 14) / pim.width, (th - 44) / pim.height)
        nw, nh = max(1, int(pim.width * sc)), max(1, int(pim.height * sc))
        res = pim.resize((nw, nh), Image.Resampling.LANCZOS)
        sheet.paste(res, (i * tw + (tw - nw) // 2, 32 + (th - 40 - nh) // 2))
        sd.rectangle([i * tw, 0, (i + 1) * tw, 28], fill=(22, 26, 32))
        sd.text((i * tw + 8, 8), label, fill=(246, 248, 252), font=font)
    sheet_p = out_dir / "clean_cartoon_proof.png"
    sheet.save(sheet_p)
    print(f"SAVED: {blend_out} | {sheet_p}")


if __name__ == "__main__":
    main()
