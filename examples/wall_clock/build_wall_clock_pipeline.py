"""
6-Step Pipeline: Classic Black Wall Clock -> Clean Line Boundary,
Crisp Watermark-Free Dial, Real 3D Blender 5.3.1 Model & 6-Panel Proof.

Target image: examples/wall_clock/ref.png (~9:57:08)
Step 6 Breakdown:
  - Objects (6 parts):
      1. Rounded glossy black outer bezel + inner white chamfer ring
      2. Circular white dial face with 60 ticks & numerals 1-12
      3. Three layered 3D hands (hour, minute, second + counterweight) & center pin
      4. Solid dark-charcoal rear housing + quartz movement battery box & mount hook
      5. Clear transparent front glass lens (specular highlight, shadow off)
      6. Subtle bold black inverted-hull outer cartoon border on bezel
  - Surface / Texture:
      * Bezel: glossy black molded plastic with crisp highlight arc
      * Dial: matte bright white printed face (clean vector-style Pillow texture, no watermarks)
      * Back housing: matte dark charcoal ABS plastic with raised movement box
      * Glass: clear flat acrylic/glass lens over dial
  - Transparency / Lighting:
      * Opaque solids: bezel, dial, hands, back housing, battery box (cast clean shadows)
      * Transparent: front glass lens (Alpha=0.08, visible_shadow=False so dial stays bright)
"""

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
REF_PATH = ROOT / "ref.png"
STEP1_DIR = ROOT / "step1_lines"
STEP1_PATH = STEP1_DIR / "step1_clean_lines.png"
DIAL_PATH = ROOT / "clock_dial_clean.png"
BLEND_PATH = ROOT / "wall_clock_final.blend"
PROOF_PATH = ROOT / "wall_clock_master_proof.png"
BLENDER_SCRIPT = ROOT / "_blender_build_clock.py"
BLENDER_EXE = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"


def build_step1_clean_lines() -> None:
    """Pure Pillow + NumPy outer boundary + inner dial contour trace."""
    STEP1_DIR.mkdir(parents=True, exist_ok=True)
    img = Image.open(REF_PATH).convert("RGB")
    arr = np.array(img, dtype=np.float32)
    h, w, _ = arr.shape

    # Detect non-white foreground mask (clock bezel + dial interior)
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    dark_mask = lum < 235

    # Fill interior of clock silhouette using row/col span
    filled = np.zeros_like(dark_mask)
    for y in range(h):
        xs = np.where(dark_mask[y])[0]
        if len(xs) >= 2:
            filled[y, xs[0]:xs[-1] + 1] = True

    # Outer boundary via 4-neighbor erosion diff
    padded = np.pad(filled, 1, constant_values=False)
    eroded = (
        padded[1:-1, 1:-1]
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    outer_edge = filled & (~eroded)

    # Thickened clean boundary + inner bezel edge detection
    bezel_mask = lum < 80
    bp = np.pad(bezel_mask, 1, constant_values=False)
    b_eroded = (
        bp[1:-1, 1:-1]
        & bp[:-2, 1:-1]
        & bp[2:, 1:-1]
        & bp[1:-1, :-2]
        & bp[1:-1, 2:]
    )
    bezel_edge = bezel_mask & (~b_eroded)

    canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    edge_union = outer_edge | bezel_edge
    # Slight 2px thickening for readability
    ep = np.pad(edge_union, 1, constant_values=False)
    thick = (
        ep[1:-1, 1:-1]
        | ep[:-2, 1:-1]
        | ep[2:, 1:-1]
        | ep[1:-1, :-2]
        | ep[1:-1, 2:]
    )
    canvas[thick] = (18, 18, 22)

    # Draw subtle center crosshair + clock hand guide lines
    ys, xs = np.where(filled)
    cx = float(xs.mean())
    cy = float(ys.mean())
    rx = float(xs.max() - xs.min()) * 0.5
    ry = float(ys.max() - ys.min()) * 0.5
    r_dial = min(rx, ry) * 0.85

    out = Image.fromarray(canvas)
    draw = ImageDraw.Draw(out)
    for label, deg, frac, width in [
        ("hour", 298.5, 0.45, 3),
        ("min", 345.0, 0.72, 2),
        ("sec", 48.0, 0.72, 1),
    ]:
        rad = math.radians(deg)
        ex = cx + math.sin(rad) * r_dial * frac
        ey = cy - math.cos(rad) * r_dial * frac
        draw.line([(cx, cy), (ex, ey)], fill=(90, 90, 95), width=width)
    draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=(18, 18, 22))
    out.save(STEP1_PATH)
    print(f"[Step 1] Saved clean boundary lines -> {STEP1_PATH}")


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    candidates = [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
        r"C:\Windows\Fonts\verdanab.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def build_clean_dial_texture(size: int = 1024) -> None:
    """Generate a crisp, watermark-free white clock dial PNG with 60 ticks & 1-12."""
    # Supersample 2x for ultra-clean anti-aliased ticks & numerals
    ss = size * 2
    img = Image.new("RGB", (ss, ss), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    cx = ss / 2.0
    cy = ss / 2.0
    R = ss * 0.495

    # Subtle soft inner rim shadow near bezel edge
    for i in range(18):
        r_ring = R - i * (ss * 0.0022)
        shade = int(218 + i * 2.1)
        shade = min(255, shade)
        draw.ellipse(
            [cx - r_ring, cy - r_ring, cx + r_ring, cy + r_ring],
            outline=(shade, shade, shade + 0),
            width=max(2, int(ss * 0.003)),
        )

    # Crisp thin dark outer perimeter ring just inside bezel
    r_outer_ring = R * 0.992
    draw.ellipse(
        [cx - r_outer_ring, cy - r_outer_ring, cx + r_outer_ring, cy + r_outer_ring],
        outline=(40, 42, 46),
        width=max(3, int(ss * 0.004)),
    )

    # 60 ticks (12 thick hour + 48 thin minute)
    tick_outer = R * 0.960
    for m in range(60):
        ang = math.radians(m * 6.0)
        is_hour = (m % 5 == 0)
        tick_inner = R * (0.878 if is_hour else 0.916)
        w_tick = int(ss * (0.0155 if is_hour else 0.0055))
        x1 = cx + math.sin(ang) * tick_inner
        y1 = cy - math.cos(ang) * tick_inner
        x2 = cx + math.sin(ang) * tick_outer
        y2 = cy - math.cos(ang) * tick_outer
        draw.line([(x1, y1), (x2, y2)], fill=(8, 8, 10), width=max(2, w_tick))

    # Clean upright modern sans-serif numerals 1-12
    font = _load_font(int(ss * 0.148))
    num_radius = R * 0.710
    for h_num in range(1, 13):
        ang = math.radians(h_num * 30.0)
        nx = cx + math.sin(ang) * num_radius
        ny = cy - math.cos(ang) * num_radius
        txt = str(h_num)
        bbox = draw.textbbox((0, 0), txt, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        tx = nx - tw / 2.0 - bbox[0]
        ty = ny - th / 2.0 - bbox[1]
        draw.text((tx, ty), txt, fill=(8, 8, 10), font=font)

    # Downsample cleanly to final size
    final = img.resize((size, size), Image.Resampling.LANCZOS)
    final.save(DIAL_PATH)
    print(f"[Dial] Saved crisp clean dial texture -> {DIAL_PATH}")


BLENDER_TEMPLATE = r'''
import math
import os
import bpy
import bmesh
from mathutils import Vector, Euler

DIAL_PATH = r"{DIAL_PATH}"
BLEND_PATH = r"{BLEND_PATH}"
OUT_DIR = r"{OUT_DIR}"

# Clear scene
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# Render settings (EEVEE, pure Standard color management)
scene.render.engine = 'BLENDER_EEVEE'
scene.render.resolution_x = 512
scene.render.resolution_y = 512
scene.render.resolution_percentage = 100
scene.render.film_transparent = False
scene.render.use_freestyle = False
scene.view_settings.view_transform = 'Standard'
scene.view_settings.look = 'None'
scene.view_settings.exposure = 0.0
scene.view_settings.gamma = 1.0
scene.eevee.taa_render_samples = 32

# Pure white camera background, softer ambient lighting for 3D depth
world = bpy.data.worlds.new("ClockWorld")
scene.world = world
nt = world.node_tree
nt.nodes.clear()
lp = nt.nodes.new("ShaderNodeLightPath")
bg_cam = nt.nodes.new("ShaderNodeBackground")
bg_cam.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
bg_cam.inputs["Strength"].default_value = 1.0
bg_env = nt.nodes.new("ShaderNodeBackground")
bg_env.inputs["Color"].default_value = (0.94, 0.95, 0.98, 1.0)
bg_env.inputs["Strength"].default_value = 0.24
mix_sh = nt.nodes.new("ShaderNodeMixShader")
out_w = nt.nodes.new("ShaderNodeOutputWorld")
nt.links.new(lp.outputs["Is Camera Ray"], mix_sh.inputs["Fac"])
nt.links.new(bg_env.outputs["Background"], mix_sh.inputs[1])
nt.links.new(bg_cam.outputs["Background"], mix_sh.inputs[2])
nt.links.new(mix_sh.outputs["Shader"], out_w.inputs["Surface"])

# Helper materials
def make_principled(name, color, roughness=0.4, metallic=0.0, coat=0.0, alpha=1.0, spec=0.5):
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = 0.08
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = spec
    if alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = alpha
        if hasattr(mat, "blend_method"):
            mat.blend_method = 'BLEND'
    return mat

def make_ink_outline_mat(name="InkOutline"):
    mat = bpy.data.materials.new(name)
    mat.use_backface_culling = True
    nt = mat.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.015, 0.015, 0.018, 1.0)
    em.inputs["Strength"].default_value = 1.0
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat

def add_inverted_hull(obj, thickness, ink_mat):
    obj.data.materials.append(ink_mat)
    mod = obj.modifiers.new("OutlineHull", 'SOLIDIFY')
    mod.thickness = -abs(thickness)
    mod.offset = 1.0
    mod.use_flip_normals = True
    mod.material_offset = len(obj.data.materials) - 1
    mod.use_quality_normals = True

mat_bezel = make_principled("ClockBezelBlack", (0.004, 0.004, 0.005), roughness=0.14, metallic=0.04, coat=0.75, spec=0.45)
mat_inner_rim = make_principled("ClockInnerRimWhite", (0.90, 0.91, 0.93), roughness=0.28, coat=0.25)
mat_hand = make_principled("ClockHandsBlack", (0.003, 0.003, 0.004), roughness=0.35, metallic=0.05, spec=0.20)
mat_back = make_principled("ClockBackCharcoal", (0.045, 0.048, 0.054), roughness=0.58)
mat_box = make_principled("MovementBox", (0.025, 0.026, 0.030), roughness=0.45)
mat_battery = make_principled("AABattery", (0.72, 0.56, 0.14), roughness=0.32, metallic=0.65)
mat_metal = make_principled("MetalPin", (0.68, 0.70, 0.72), roughness=0.22, metallic=0.92)
mat_glass = make_principled("ClockGlass", (0.96, 0.98, 1.0), roughness=0.03, metallic=0.0, coat=0.9, alpha=0.032, spec=0.65)
mat_ink = make_ink_outline_mat()

# Dial material (crisp pure white face with deep black numerals/ticks)
mat_dial = bpy.data.materials.new("ClockDialFace")
dnt = mat_dial.node_tree
dnt.nodes.clear()
tex_node = dnt.nodes.new("ShaderNodeTexImage")
img = bpy.data.images.load(DIAL_PATH)
img.pack()
tex_node.image = img
dbsdf = dnt.nodes.new("ShaderNodeBsdfPrincipled")
dbsdf.inputs["Roughness"].default_value = 0.88
dbsdf.inputs["Specular IOR Level"].default_value = 0.05
if "Emission Strength" in dbsdf.inputs:
    dnt.links.new(tex_node.outputs["Color"], dbsdf.inputs["Emission Color"])
    dbsdf.inputs["Emission Strength"].default_value = 0.88
dnt.links.new(tex_node.outputs["Color"], dbsdf.inputs["Base Color"])
dout = dnt.nodes.new("ShaderNodeOutputMaterial")
dnt.links.new(dbsdf.outputs["BSDF"], dout.inputs["Surface"])

# Dimensions (front faces -Y, up is +Z, right is +X)
R_OUTER = 1.00
R_INNER = 0.855
DIAL_Y = -0.015
GLASS_Y = -0.105

def create_revolved_profile(name, profile_ry, segs=96, mat=None):
    """Revolve list of (radius, y) points around the Y axis."""
    bm = bmesh.new()
    rings = []
    for r, y in profile_ry:
        ring = []
        for i in range(segs):
            ang = 2.0 * math.pi * i / segs
            v = bm.verts.new((r * math.cos(ang), y, r * math.sin(ang)))
            ring.append(v)
        rings.append(ring)
    n_rings = len(rings)
    for k in range(n_rings):
        r0 = rings[k]
        r1 = rings[(k + 1) % n_rings]
        for i in range(segs):
            ni = (i + 1) % segs
            bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    if mat:
        obj.data.materials.append(mat)
    return obj

# 1. Rounded Glossy Black Outer Bezel
bezel_profile = [
    (R_INNER, -0.018),
    (R_INNER + 0.008, -0.075),
    (R_INNER + 0.022, -0.115),
    (R_INNER + 0.048, -0.142),
    (R_INNER + 0.082, -0.146),
    (R_INNER + 0.114, -0.128),
    (R_INNER + 0.136, -0.085),
    (R_OUTER, -0.020),
    (R_OUTER, 0.075),
    (R_OUTER - 0.018, 0.135),
    (R_OUTER - 0.060, 0.165),
    (R_INNER + 0.012, 0.165),
    (R_INNER + 0.012, 0.020),
]
bezel_obj = create_revolved_profile("ClockBezel", bezel_profile, segs=96, mat=mat_bezel)
add_inverted_hull(bezel_obj, 0.011, mat_ink)

# Thin inner white chamfer rim
rim_profile = [
    (R_INNER - 0.005, DIAL_Y - 0.004),
    (R_INNER + 0.004, DIAL_Y - 0.004),
    (R_INNER + 0.008, -0.098),
    (R_INNER - 0.003, -0.098),
]
rim_obj = create_revolved_profile("ClockInnerRim", rim_profile, segs=96, mat=mat_inner_rim)

# 2. Circular Dial Face with exact front-facing UV mapping
bm = bmesh.new()
uv_layer = bm.loops.layers.uv.new("UVMap")
segs = 96
center_v = bm.verts.new((0.0, DIAL_Y, 0.0))
edge_vs = []
for i in range(segs):
    ang = 2.0 * math.pi * i / segs
    edge_vs.append(bm.verts.new((R_INNER * math.cos(ang), DIAL_Y, R_INNER * math.sin(ang))))
for i in range(segs):
    ni = (i + 1) % segs
    f = bm.faces.new((center_v, edge_vs[ni], edge_vs[i]))  # normal points -Y toward front camera
    for loop in f.loops:
        co = loop.vert.co
        u = 0.5 + co.x / (2.0 * R_INNER)
        v = 0.5 + co.z / (2.0 * R_INNER)
        loop[uv_layer].uv = (u, v)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
# Ensure normals face -Y
for f in bm.faces:
    if f.normal.y > 0:
        f.normal_flip()
dial_mesh = bpy.data.meshes.new("ClockDial")
bm.to_mesh(dial_mesh)
bm.free()
dial_obj = bpy.data.objects.new("ClockDial", dial_mesh)
dial_obj.data.materials.append(mat_dial)
scene.collection.objects.link(dial_obj)

# 3. Clock Hands at ~9:57:08 (layered in Y so zero Z-fighting)
def create_hand(name, theta_cw_deg, length_fwd, length_back, w_base, w_tip, y_pos, thick=0.012, mat=mat_hand):
    bm = bmesh.new()
    # Build in local XZ plane (+Z is pointing direction), thickness in Y
    hw_b = w_base * 0.5
    hw_t = w_tip * 0.5
    pts = [
        (-hw_b, -length_back),
        (hw_b, -length_back),
        (hw_t, length_fwd),
        (-hw_t, length_fwd),
    ]
    front_vs = [bm.verts.new((x, y_pos - thick * 0.5, z)) for x, z in pts]
    back_vs = [bm.verts.new((x, y_pos + thick * 0.5, z)) for x, z in pts]
    bm.faces.new(front_vs)
    bm.faces.new(list(reversed(back_vs)))
    for i in range(4):
        ni = (i + 1) % 4
        bm.faces.new((front_vs[i], back_vs[i], back_vs[ni], front_vs[ni]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat)
    # Clockwise rotation from +Z around +Y camera axis:
    # For vector (0, 0, z), rotating by Euler((0, +theta, 0)) moves +Z toward +X (clockwise when viewed from -Y)!
    obj.rotation_euler = Euler((0.0, math.radians(theta_cw_deg), 0.0), 'XYZ')
    scene.collection.objects.link(obj)
    return obj

# Hour hand: pointing just under 10 (~9:57 -> 298.5 deg CW)
create_hand("HourHand", 298.5, length_fwd=0.455, length_back=0.04, w_base=0.048, w_tip=0.042, y_pos=-0.036, thick=0.011)
# Minute hand: pointing at ~57.5 min (345.0 deg CW)
create_hand("MinuteHand", 345.0, length_fwd=0.695, length_back=0.05, w_base=0.034, w_tip=0.022, y_pos=-0.054, thick=0.010)
# Second hand: pointing at ~8.0 sec (48.0 deg CW) with short counterweight tail
create_hand("SecondHand", 48.0, length_fwd=0.635, length_back=0.220, w_base=0.016, w_tip=0.008, y_pos=-0.072, thick=0.007)
# Thickened counterweight paddle on second hand tail
create_hand("SecondHandTail", 228.0, length_fwd=0.220, length_back=0.0, w_base=0.028, w_tip=0.028, y_pos=-0.072, thick=0.007)

# Center pin cap
bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.048, depth=0.026, location=(0.0, -0.072, 0.0), rotation=(math.pi / 2, 0, 0))
cap = bpy.context.active_object
cap.name = "CenterCap"
cap.data.materials.append(mat_hand)
for p in cap.data.polygons:
    p.use_smooth = True

bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.016, depth=0.012, location=(0.0, -0.084, 0.0), rotation=(math.pi / 2, 0, 0))
pin = bpy.context.active_object
pin.name = "CenterMetalPin"
pin.data.materials.append(mat_metal)
for p in pin.data.polygons:
    p.use_smooth = True

# 4. Solid Back Housing + Quartz Movement Box + AA Battery + Wall Mount Hook
bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=R_INNER + 0.02, depth=0.14, location=(0.0, 0.095, 0.0), rotation=(math.pi / 2, 0, 0))
back_plate = bpy.context.active_object
back_plate.name = "ClockBackHousing"
back_plate.data.materials.append(mat_back)
for p in back_plate.data.polygons:
    p.use_smooth = True
add_inverted_hull(back_plate, 0.008, mat_ink)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.21, 0.0))
mbox = bpy.context.active_object
mbox.name = "QuartzMovementBox"
mbox.scale = (0.34, 0.11, 0.34)
mbox.data.materials.append(mat_box)
bev = mbox.modifiers.new("Bevel", 'BEVEL')
bev.width = 0.025
bev.segments = 3

# AA battery nestled inside lower half of movement box
bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.042, depth=0.22, location=(0.0, 0.258, -0.085), rotation=(0.0, math.pi / 2, 0.0))
batt = bpy.context.active_object
batt.name = "AABattery"
batt.data.materials.append(mat_battery)
for p in batt.data.polygons:
    p.use_smooth = True

# Wall mount bracket / keyhole at top of movement box
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.225, 0.22))
hook = bpy.context.active_object
hook.name = "WallMountHook"
hook.scale = (0.12, 0.06, 0.11)
hook.data.materials.append(mat_box)

# 5. Subtle Transparent Front Glass Lens (casts NO shadow over dial)
bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=R_INNER + 0.002, depth=0.008, location=(0.0, GLASS_Y, 0.0), rotation=(math.pi / 2, 0, 0))
glass = bpy.context.active_object
glass.name = "FrontGlassLens"
glass.data.materials.append(mat_glass)
glass.visible_shadow = False
for p in glass.data.polygons:
    p.use_smooth = True

# Studio Lighting (crisp glossy highlight on upper-left bezel, clean soft fill)
def add_area_light(name, loc, target, energy, size, color=(1.0, 1.0, 1.0)):
    ld = bpy.data.lights.new(name, type='AREA')
    ld.energy = energy
    ld.size = size
    ld.color = color
    lo = bpy.data.objects.new(name, ld)
    lo.location = loc
    direction = Vector(target) - Vector(loc)
    lo.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
    scene.collection.objects.link(lo)
    return lo

add_area_light("KeyLight", (-1.4, -3.2, 2.2), (0, 0, 0), energy=120.0, size=1.4)
add_area_light("RimLight", (2.1, -1.6, 1.4), (0, 0, 0), energy=45.0, size=2.0)
add_area_light("BackFill", (1.2, 3.0, 1.2), (0, 0, 0), energy=65.0, size=2.4)

# Camera setup
cam_data = bpy.data.cameras.new("ClockCam")
cam_data.type = 'ORTHO'
cam_data.ortho_scale = 2.38
cam = bpy.data.objects.new("ClockCam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam

# Save blend positioned at default front view
cam.location = (0.0, -4.0, 0.0)
cam.rotation_euler = (Vector((0, 0, 0)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)
print(f"[Blender] Saved {BLEND_PATH}")

# Render 4 angles
views = [
    ("clock_000.png", (0.0, -4.0, 0.0)),
    ("clock_045.png", (2.8, -2.8, 0.5)),
    ("clock_090.png", (4.0, 0.0, 0.0)),
    ("clock_180.png", (0.0, 4.0, 0.0)),
]
for fname, loc in views:
    cam.location = loc
    cam.rotation_euler = (Vector((0, 0, 0)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = os.path.join(OUT_DIR, fname)
    bpy.ops.render.render(write_still=True)
    print(f"[Render] Saved {fname}")
'''


def run_blender_build() -> None:
    script_text = (
        BLENDER_TEMPLATE
        .replace("{DIAL_PATH}", str(DIAL_PATH))
        .replace("{BLEND_PATH}", str(BLEND_PATH))
        .replace("{OUT_DIR}", str(ROOT))
    )
    BLENDER_SCRIPT.write_text(script_text, encoding="utf-8")
    cmd = [BLENDER_EXE, "--background", "--python", str(BLENDER_SCRIPT)]
    print("[Blender] Running:", " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        print(res.stdout[-1500:])
        print(res.stderr[-1500:])
        raise RuntimeError(f"Blender failed with exit code {res.returncode}")
    print("[Blender] Build & 4-angle renders complete.")


def stitch_master_proof() -> None:
    """Create 6-panel proof: Original | Step 1 | 000 | 045 | 090 | 180."""
    panels = [
        ("Original Ref", REF_PATH),
        ("Step 1 Boundary", STEP1_PATH),
        ("000° Front (3D)", ROOT / "clock_000.png"),
        ("045° 3/4 (3D)", ROOT / "clock_045.png"),
        ("090° Side (3D)", ROOT / "clock_090.png"),
        ("180° Back (3D)", ROOT / "clock_180.png"),
    ]
    pw, ph = 384, 384
    header = 38
    sheet = Image.new("RGB", (pw * 3, (ph + header) * 2), (24, 26, 30))
    draw = ImageDraw.Draw(sheet)
    font = _load_font(20)

    for idx, (label, path) in enumerate(panels):
        row = idx // 3
        col = idx % 3
        x0 = col * pw
        y0 = row * (ph + header)
        im = Image.open(path).convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
        sheet.paste(im, (x0, y0 + header))
        draw.text((x0 + 14, y0 + 8), label, fill=(240, 242, 246), font=font)
        draw.rectangle([x0, y0 + header, x0 + pw - 1, y0 + header + ph - 1], outline=(70, 74, 82), width=1)

    sheet.save(PROOF_PATH)
    print(f"[Proof] Saved 6-panel master proof -> {PROOF_PATH}")


def main() -> None:
    if not REF_PATH.exists():
        raise FileNotFoundError(f"Missing reference image: {REF_PATH}")
    build_step1_clean_lines()
    build_clean_dial_texture(1024)
    run_blender_build()
    stitch_master_proof()


if __name__ == "__main__":
    main()
