"""
6-Step Pipeline: Stylized 3D Chibi Character -> Clean Line Boundary,
Full Volumetric Blender 5.3.1 Character (Front/3-4/Side/Back) & 6-Panel Proof.

Target image: examples/cartoon_character/ref.png
Step 6 Breakdown:
  - Objects:
      1. Rounded chibi head + sculpted C-shape ears + recessed inner hollows
      2. Wild spiky ash-brown sculpted hair (~28 tapered curved strands, front/top/back)
      3. Expressive face: white sclera eyes, blue-gray irises, dark pupils, catchlights,
         thick arched gray-brown eyebrows, bulbous peach nose, curved happy smile
      4. Thick rust-brown wayfarer glasses frame + bridge + temples + clear lenses
      5. Long-sleeve burnt-orange button-up shirt (collar, placket, 3 buttons, cuffs)
      6. Open light-beige felt vest (folded lapel collar, 3 left buttons, clean hem)
      7. Sculpted relaxed peach hands tucked beside hips
      8. Taupe/olive-gray pants + pelvis + legs
      9. Chunky rounded beige/gray boots (flat rubber soles, rounded toes, folded cuffs)
  - Surface / Texture:
      * Skin: soft matte vinyl/clay (Roughness=0.52, Subsurface=0.18)
      * Hair: matte ash-brown/taupe sculpted locks (Roughness=0.70)
      * Glasses frame: satin-matte rust-brown (Roughness=0.28, Coat=0.35)
      * Shirt/Vest/Pants: soft matte felt/cotton (Roughness=0.82)
      * Boots/Soles: matte gray-taupe leather & rubber (Roughness=0.65)
      * Subtle dark cartoon inverted-hull outline on silhouette parts
  - Transparency / Lighting:
      * Opaque solids: entire character body, hair, clothes, boots (cast clean soft shadows)
      * Transparent: thin clear lenses inside glasses (Alpha=0.045, visible_shadow=False)
      * Watermarks ('dreamstime') completely excluded
"""

import math
import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
REF_PATH = ROOT / "ref.png"
STEP1_DIR = ROOT / "step1_lines"
STEP1_PATH = STEP1_DIR / "step1_clean_lines.png"
BLEND_PATH = ROOT / "cartoon_character_final.blend"
PROOF_PATH = ROOT / "cartoon_character_master_proof.png"
BLENDER_SCRIPT = ROOT / "_blender_build_character.py"
BLENDER_EXE = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    for path in (
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
    ):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def build_step1_clean_lines() -> None:
    """Pure Pillow + NumPy clean outer silhouette + major interior contours."""
    STEP1_DIR.mkdir(parents=True, exist_ok=True)
    img = Image.open(REF_PATH).convert("RGB")
    arr = np.array(img, dtype=np.float32)
    h, w, _ = arr.shape

    # Suppress subtle gray watermark circles by requiring color saturation or darker luminance
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    fg = (lum < 218) | (sat > 18)

    # Remove tiny isolated specks
    fp = np.pad(fg, 1, constant_values=False)
    nbrs = (
        fp[:-2, 1:-1].astype(np.int32)
        + fp[2:, 1:-1].astype(np.int32)
        + fp[1:-1, :-2].astype(np.int32)
        + fp[1:-1, 2:].astype(np.int32)
        + fp[1:-1, 1:-1].astype(np.int32)
    )
    fg = nbrs >= 3

    # Outer contour via erosion diff
    p = np.pad(fg, 1, constant_values=False)
    er = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    outer = fg & (~er)

    # Clean interior luminance gradient edges (Sobel magnitude)
    gx = np.zeros_like(lum)
    gy = np.zeros_like(lum)
    gx[:, 1:-1] = lum[:, 2:] - lum[:, :-2]
    gy[1:-1, :] = lum[2:, :] - lum[:-2, :]
    gmag = np.sqrt(gx * gx + gy * gy)
    inner = fg & (gmag > 32.0)

    canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    canvas[inner] = (110, 110, 118)
    ep = np.pad(outer, 1, constant_values=False)
    outer_thick = ep[1:-1, 1:-1] | ep[:-2, 1:-1] | ep[2:, 1:-1] | ep[1:-1, :-2] | ep[1:-1, 2:]
    canvas[outer_thick] = (16, 16, 20)

    Image.fromarray(canvas).save(STEP1_PATH)
    print(f"[Step 1] Saved clean boundary lines -> {STEP1_PATH}")


BLENDER_TEMPLATE = r'''
import math
import os
import bpy
import bmesh
from mathutils import Vector, Euler, Matrix

BLEND_PATH = r"{BLEND_PATH}"
OUT_DIR = r"{OUT_DIR}"

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# Render setup (EEVEE, Standard color management)
scene.render.engine = 'BLENDER_EEVEE'
scene.render.resolution_x = 512
scene.render.resolution_y = 640
scene.render.resolution_percentage = 100
scene.render.film_transparent = False
scene.render.use_freestyle = False
scene.view_settings.view_transform = 'Standard'
scene.view_settings.look = 'None'
scene.view_settings.exposure = 0.0
scene.view_settings.gamma = 1.0
scene.eevee.taa_render_samples = 32

# Pure white camera background with soft studio environment for sculpting depth
world = bpy.data.worlds.new("CharWorld")
scene.world = world
nt = world.node_tree
nt.nodes.clear()
lp = nt.nodes.new("ShaderNodeLightPath")
bg_cam = nt.nodes.new("ShaderNodeBackground")
bg_cam.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
bg_cam.inputs["Strength"].default_value = 1.0
bg_env = nt.nodes.new("ShaderNodeBackground")
bg_env.inputs["Color"].default_value = (1.0, 0.98, 0.96, 1.0)
bg_env.inputs["Strength"].default_value = 0.28
mix_sh = nt.nodes.new("ShaderNodeMixShader")
out_w = nt.nodes.new("ShaderNodeOutputWorld")
nt.links.new(lp.outputs["Is Camera Ray"], mix_sh.inputs["Fac"])
nt.links.new(bg_env.outputs["Background"], mix_sh.inputs[1])
nt.links.new(bg_cam.outputs["Background"], mix_sh.inputs[2])
nt.links.new(mix_sh.outputs["Shader"], out_w.inputs["Surface"])

# Materials
def make_mat(name, color, roughness=0.6, sss=0.0, coat=0.0, metallic=0.0, alpha=1.0):
    mat = bpy.data.materials.new(name)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if sss > 0.0 and "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = sss
        if "Subsurface Scale" in bsdf.inputs:
            bsdf.inputs["Subsurface Scale"].default_value = 0.04
    if coat > 0.0 and "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = alpha
        if hasattr(mat, "blend_method"):
            mat.blend_method = 'BLEND'
    return mat

def make_ink_mat(name="InkOutline"):
    mat = bpy.data.materials.new(name)
    mat.use_backface_culling = True
    nt = mat.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.045, 0.032, 0.025, 1.0)
    em.inputs["Strength"].default_value = 1.0
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat

def smooth_obj(obj):
    for p in obj.data.polygons:
        p.use_smooth = True

def add_outline(obj, thickness, ink_mat):
    obj.data.materials.append(ink_mat)
    mod = obj.modifiers.new("OutlineHull", 'SOLIDIFY')
    mod.thickness = -abs(thickness)
    mod.offset = 1.0
    mod.use_flip_normals = True
    mod.material_offset = len(obj.data.materials) - 1
    mod.use_quality_normals = True

mat_skin = make_mat("Skin", (0.80, 0.49, 0.30), roughness=0.52, sss=0.20)
mat_skin_inner = make_mat("EarInner", (0.62, 0.30, 0.18), roughness=0.62, sss=0.10)
mat_hair = make_mat("HairAshBrown", (0.43, 0.32, 0.25), roughness=0.72)
mat_hair_dark = make_mat("HairRoots", (0.30, 0.21, 0.16), roughness=0.76)
mat_brow = make_mat("Eyebrows", (0.28, 0.22, 0.19), roughness=0.78)
mat_glasses = make_mat("GlassesRust", (0.44, 0.14, 0.04), roughness=0.26, coat=0.40)
mat_lens = make_mat("GlassesLens", (0.94, 0.98, 1.0), roughness=0.04, coat=0.9, alpha=0.04)
mat_sclera = make_mat("EyeWhite", (0.96, 0.96, 0.95), roughness=0.16, coat=0.45)
mat_iris = make_mat("EyeIrisBlue", (0.12, 0.25, 0.34), roughness=0.18, coat=0.5)
mat_pupil = make_mat("EyePupil", (0.015, 0.015, 0.02), roughness=0.12)
mat_catch = make_mat("EyeCatchlight", (1.0, 1.0, 1.0), roughness=0.05)
# Make catchlight slightly emissive
em_catch = mat_catch.node_tree.nodes.get("Principled BSDF")
if em_catch and "Emission Strength" in em_catch.inputs:
    em_catch.inputs["Emission Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    em_catch.inputs["Emission Strength"].default_value = 1.8
mat_mouth = make_mat("MouthLine", (0.24, 0.08, 0.05), roughness=0.55)
mat_shirt = make_mat("ShirtOrange", (0.72, 0.25, 0.06), roughness=0.80)
mat_shirt_btn = make_mat("ShirtButton", (0.46, 0.15, 0.04), roughness=0.45)
mat_vest = make_mat("VestBeige", (0.58, 0.49, 0.40), roughness=0.86)
mat_vest_btn = make_mat("VestButton", (0.42, 0.34, 0.27), roughness=0.48)
mat_pants = make_mat("PantsTaupe", (0.37, 0.32, 0.26), roughness=0.84)
mat_boot = make_mat("BootBeige", (0.48, 0.41, 0.34), roughness=0.72)
mat_boot_toe = make_mat("BootToeGray", (0.41, 0.38, 0.35), roughness=0.66)
mat_sole = make_mat("BootSole", (0.27, 0.24, 0.22), roughness=0.78)
mat_ink = make_ink_mat()

# Parent empty for subtle charming head tilt
head_pivot = bpy.data.objects.new("HeadPivot", None)
head_pivot.location = (0.0, 0.0, 1.02)
head_pivot.rotation_euler = Euler((0.0, math.radians(-2.5), 0.0), 'XYZ')
scene.collection.objects.link(head_pivot)

def parent_to_head(obj):
    obj.parent = head_pivot

def add_uv_sphere(name, loc, scale, mat, segs=32, rings=24, rot=(0, 0, 0), outline=0.0):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segs, ring_count=rings, radius=1.0, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    o.scale = scale
    o.data.materials.append(mat)
    smooth_obj(o)
    if outline > 0:
        add_outline(o, outline, mat_ink)
    return o

# ==========================================
# 1. CHUNKY BOOTS / SNEAKERS & LEGS
# ==========================================
for side, sx in [("L", -1.0), ("R", 1.0)]:
    bx = sx * 0.165
    # Flat rubber sole
    bpy.ops.mesh.primitive_cylinder_add(vertices=36, radius=0.145, depth=0.055, location=(bx, -0.055, 0.028))
    sole = bpy.context.active_object
    sole.name = f"BootSole_{side}"
    sole.scale = (0.95, 1.38, 1.0)
    sole.data.materials.append(mat_sole)
    bev = sole.modifiers.new("Bevel", 'BEVEL')
    bev.width = 0.012
    bev.segments = 3
    smooth_obj(sole)
    add_outline(sole, 0.004, mat_ink)

    # Rounded chunky toe box
    toe = add_uv_sphere(f"BootToe_{side}", (bx, -0.085, 0.102), (0.132, 0.185, 0.088), mat_boot_toe, segs=32, rings=20, outline=0.004)
    # Main upper shoe
    upper = add_uv_sphere(f"BootUpper_{side}", (bx, -0.015, 0.135), (0.125, 0.155, 0.105), mat_boot, segs=28, rings=18)
    # Tongue / strap wrap band across instep
    bpy.ops.mesh.primitive_torus_add(major_radius=0.112, minor_radius=0.028, location=(bx, -0.055, 0.145), rotation=(math.radians(52), 0, 0))
    strap = bpy.context.active_object
    strap.name = f"BootStrap_{side}"
    strap.scale = (1.05, 0.85, 1.15)
    strap.data.materials.append(mat_boot)
    smooth_obj(strap)

    # Folded sock / boot ankle cuffs (2 stacked snug rings)
    for ci, (cz, cr, mr) in enumerate([(0.205, 0.098, 0.028), (0.258, 0.094, 0.026)]):
        bpy.ops.mesh.primitive_torus_add(major_radius=cr, minor_radius=mr, location=(bx, 0.0, cz))
        cuff = bpy.context.active_object
        cuff.name = f"BootCuff_{side}_{ci}"
        cuff.scale = (1.04, 1.0, 1.15)
        cuff.data.materials.append(mat_boot)
        smooth_obj(cuff)

    # Pants leg cylinder
    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.102, depth=0.22, location=(bx * 0.90, 0.0, 0.37))
    leg = bpy.context.active_object
    leg.name = f"PantsLeg_{side}"
    leg.scale = (1.04, 1.0, 1.0)
    leg.data.materials.append(mat_pants)
    smooth_obj(leg)

# Pants pelvis / hips
pelvis = add_uv_sphere("PantsPelvis", (0.0, 0.0, 0.48), (0.245, 0.175, 0.145), mat_pants, segs=32, rings=20)

# ==========================================
# 2. ORANGE SHIRT, BUTTONS, COLLAR & ARMS
# ==========================================
shirt_body = add_uv_sphere("ShirtTorso", (0.0, -0.005, 0.72), (0.235, 0.172, 0.275), mat_shirt, segs=32, rings=24)

# Vertical shirt placket strip
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, -0.172, 0.70))
placket = bpy.context.active_object
placket.name = "ShirtPlacket"
placket.scale = (0.048, 0.025, 0.42)
placket.data.materials.append(mat_shirt)
bev = placket.modifiers.new("Bevel", 'BEVEL')
bev.width = 0.012
bev.segments = 2

# 3 shirt buttons
for bi, bz in enumerate([0.74, 0.65, 0.56]):
    add_uv_sphere(f"ShirtBtn_{bi}", (0.0, -0.184, bz), (0.018, 0.010, 0.018), mat_shirt_btn, segs=16, rings=10)

# Shirt pointed V-collar
for side, sx in [("L", -1.0), ("R", 1.0)]:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(sx * 0.055, -0.115, 0.945), rotation=(math.radians(24), math.radians(sx * 32), math.radians(sx * 18)))
    col = bpy.context.active_object
    col.name = f"ShirtCollar_{side}"
    col.scale = (0.088, 0.032, 0.095)
    col.data.materials.append(mat_shirt)
    bev = col.modifiers.new("Bevel", 'BEVEL')
    bev.width = 0.012
    bev.segments = 3
    smooth_obj(col)

# Arms (swept curved sleeves + rolled cuff + sculpted hand)
def build_arm(side, sx):
    curve_data = bpy.data.curves.new(f"SleeveCurve_{side}", type='CURVE')
    curve_data.dimensions = '3D'
    curve_data.bevel_depth = 0.068
    curve_data.bevel_resolution = 8
    curve_data.resolution_u = 16
    spline = curve_data.splines.new('BEZIER')
    pts = [
        (sx * 0.21, 0.00, 0.90),
        (sx * 0.285, -0.01, 0.77),
        (sx * 0.305, -0.03, 0.58),
    ]
    spline.bezier_points.add(len(pts) - 1)
    for i, co in enumerate(pts):
        bp = spline.bezier_points[i]
        bp.co = co
        bp.handle_left_type = 'AUTO'
        bp.handle_right_type = 'AUTO'
        bp.radius = 1.08 - 0.14 * i
    arm_obj = bpy.data.objects.new(f"ShirtSleeve_{side}", curve_data)
    arm_obj.data.materials.append(mat_shirt)
    scene.collection.objects.link(arm_obj)

    # Rolled sleeve cuff
    bpy.ops.mesh.primitive_torus_add(major_radius=0.062, minor_radius=0.024, location=(sx * 0.305, -0.032, 0.57), rotation=(math.radians(8), math.radians(-sx * 8), 0))
    cuff = bpy.context.active_object
    cuff.name = f"SleeveCuff_{side}"
    cuff.data.materials.append(mat_shirt)
    smooth_obj(cuff)

    # Sculpted rounded hand + thumb
    palm = add_uv_sphere(f"HandPalm_{side}", (sx * 0.295, -0.035, 0.485), (0.052, 0.044, 0.072), mat_skin, segs=24, rings=16, outline=0.003)
    thumb = add_uv_sphere(f"HandThumb_{side}", (sx * 0.248, -0.052, 0.505), (0.022, 0.020, 0.036), mat_skin, segs=16, rings=12, rot=(0, math.radians(-sx * 24), 0))

build_arm("L", -1.0)
build_arm("R", 1.0)

# ==========================================
# 3. OPEN BEIGE FELT VEST (SEAMLESS BACK) + LAPEL COLLAR
# ==========================================
def build_seamless_vest():
    bm = bmesh.new()
    segs_z = 14
    segs_a = 38
    # Continuous wrap from viewer's right front edge (-68 deg) through back (+90 deg) to left front edge (+248 deg)
    a_start = math.radians(-68)
    a_end = math.radians(248)
    grid = []
    for iz in range(segs_z):
        tz = iz / (segs_z - 1)
        z = 0.45 + tz * 0.51
        rx = 0.268 - 0.032 * tz + 0.014 * math.sin(tz * math.pi)
        ry = 0.198 - 0.022 * tz
        row = []
        for ia in range(segs_a):
            ta = ia / (segs_a - 1)
            ang = a_start + ta * (a_end - a_start)
            x = rx * math.cos(ang)
            y = ry * math.sin(ang)
            row.append(bm.verts.new((x, y, z)))
        grid.append(row)
    for iz in range(segs_z - 1):
        for ia in range(segs_a - 1):
            bm.faces.new((grid[iz][ia], grid[iz][ia + 1], grid[iz + 1][ia + 1], grid[iz + 1][ia]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("VestBody")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("VestBody", mesh)
    obj.data.materials.append(mat_vest)
    sol = obj.modifiers.new("Solidify", 'SOLIDIFY')
    sol.thickness = 0.036
    sol.offset = 0.5
    bev = obj.modifiers.new("Bevel", 'BEVEL')
    bev.width = 0.008
    bev.segments = 2
    smooth_obj(obj)
    add_outline(obj, 0.004, mat_ink)
    scene.collection.objects.link(obj)

    for side, sx in [("L", -1.0), ("R", 1.0)]:
        curve_data = bpy.data.curves.new(f"VestLapel_{side}", type='CURVE')
        curve_data.dimensions = '3D'
        curve_data.bevel_depth = 0.044
        curve_data.bevel_resolution = 6
        sp = curve_data.splines.new('BEZIER')
        lpts = [
            (0.0, 0.145, 0.99),
            (sx * 0.17, 0.04, 0.97),
            (sx * 0.14, -0.155, 0.86),
            (sx * 0.105, -0.185, 0.72),
        ]
        sp.bezier_points.add(len(lpts) - 1)
        for i, co in enumerate(lpts):
            bp = sp.bezier_points[i]
            bp.co = co
            bp.handle_left_type = 'AUTO'
            bp.handle_right_type = 'AUTO'
            bp.radius = 0.95 - 0.15 * i
        lap = bpy.data.objects.new(f"VestLapel_{side}", curve_data)
        lap.data.materials.append(mat_vest)
        scene.collection.objects.link(lap)

build_seamless_vest()

# 3 vest buttons on viewer's left front edge
for bi, bz in enumerate([0.76, 0.63, 0.51]):
    add_uv_sphere(f"VestBtn_{bi}", (-0.118, -0.200, bz), (0.017, 0.010, 0.017), mat_vest_btn, segs=16, rings=10)

# ==========================================
# 4. NECK, CHIBI HEAD & SCULPTED EARS
# ==========================================
bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.115, depth=0.18, location=(0.0, 0.0, 0.99))
neck = bpy.context.active_object
neck.name = "Neck"
neck.data.materials.append(mat_skin)
smooth_obj(neck)

# Big charming rounded chibi head (local to head_pivot at z=1.02)
head = add_uv_sphere("Head", (0.0, 0.0, 0.30), (0.375, 0.345, 0.335), mat_skin, segs=48, rings=36, outline=0.005)
parent_to_head(head)

# Subtle sculpted cheeks (blended softly into oval head)
for side, sx in [("L", -1.0), ("R", 1.0)]:
    cheek = add_uv_sphere(f"Cheek_{side}", (sx * 0.175, -0.135, 0.215), (0.145, 0.115, 0.110), mat_skin, segs=24, rings=18)
    parent_to_head(cheek)

    # Ears sticking out playfully with inner hollow
    ear = add_uv_sphere(f"Ear_{side}", (sx * 0.39, 0.025, 0.235), (0.068, 0.052, 0.095), mat_skin, segs=24, rings=16, rot=(0, math.radians(-sx * 16), math.radians(sx * 12)), outline=0.004)
    parent_to_head(ear)
    ear_in = add_uv_sphere(f"EarInner_{side}", (sx * 0.402, -0.015, 0.232), (0.036, 0.026, 0.056), mat_skin_inner, segs=18, rings=12, rot=(0, math.radians(-sx * 16), math.radians(sx * 12)))
    parent_to_head(ear_in)

# ==========================================
# 5. FACE: EYES, BROWS, NOSE, SMILE & GLASSES
# ==========================================
for side, sx in [("L", -1.0), ("R", 1.0)]:
    ex = sx * 0.132
    ez = 0.355
    # White eyeball
    eye = add_uv_sphere(f"EyeWhite_{side}", (ex, -0.258, ez), (0.088, 0.065, 0.094), mat_sclera, segs=28, rings=20)
    parent_to_head(eye)
    # Blue-gray iris (slightly looking straight-up-front for friendly spark)
    iris = add_uv_sphere(f"EyeIris_{side}", (ex * 0.96, -0.312, ez - 0.006), (0.044, 0.022, 0.046), mat_iris, segs=24, rings=14)
    parent_to_head(iris)
    # Dark pupil
    pupil = add_uv_sphere(f"EyePupil_{side}", (ex * 0.96, -0.328, ez - 0.006), (0.023, 0.012, 0.024), mat_pupil, segs=20, rings=12)
    parent_to_head(pupil)
    # Crisp white catchlight dot
    catch = add_uv_sphere(f"EyeCatch_{side}", (ex * 0.96 + 0.014, -0.335, ez + 0.016), (0.012, 0.008, 0.012), mat_catch, segs=14, rings=10)
    parent_to_head(catch)

    # Thick arched ash-gray-brown eyebrows above glasses
    bc = bpy.data.curves.new(f"Brow_{side}", type='CURVE')
    bc.dimensions = '3D'
    bc.bevel_depth = 0.024
    bc.bevel_resolution = 5
    bsp = bc.splines.new('BEZIER')
    bpts = [
        (sx * 0.065, -0.322, 0.492),
        (sx * 0.145, -0.312, 0.506),
        (sx * 0.228, -0.278, 0.482),
    ]
    bsp.bezier_points.add(len(bpts) - 1)
    for i, co in enumerate(bpts):
        bp = bsp.bezier_points[i]
        bp.co = co
        bp.handle_left_type = 'AUTO'
        bp.handle_right_type = 'AUTO'
        bp.radius = 0.95 - 0.18 * (i == 2)
    brow = bpy.data.objects.new(f"Eyebrow_{side}", bc)
    brow.data.materials.append(mat_brow)
    scene.collection.objects.link(brow)
    parent_to_head(brow)

# Bulbous friendly peach nose right below bridge
nose = add_uv_sphere("Nose", (0.0, -0.365, 0.265), (0.068, 0.072, 0.064), mat_skin, segs=28, rings=20, outline=0.003)
parent_to_head(nose)

# Warm gentle curved smile line
sc = bpy.data.curves.new("SmileLine", type='CURVE')
sc.dimensions = '3D'
sc.bevel_depth = 0.009
sc.bevel_resolution = 4
ssp = sc.splines.new('BEZIER')
spts = [
    (-0.155, -0.295, 0.205),
    (-0.075, -0.340, 0.148),
    (0.0, -0.352, 0.138),
    (0.075, -0.340, 0.148),
    (0.155, -0.295, 0.205),
]
ssp.bezier_points.add(len(spts) - 1)
for i, co in enumerate(spts):
    bp = ssp.bezier_points[i]
    bp.co = co
    bp.handle_left_type = 'AUTO'
    bp.handle_right_type = 'AUTO'
    bp.radius = 0.7 if i in (0, 4) else 1.15
smile = bpy.data.objects.new("Smile", sc)
smile.data.materials.append(mat_mouth)
scene.collection.objects.link(smile)
parent_to_head(smile)

# Big rust-brown rounded-square wayfarer glasses frame
def build_glasses_rim(side, sx):
    cx = sx * 0.152
    cz = 0.360
    cy = -0.338
    hw = 0.118
    hh = 0.104
    curve_data = bpy.data.curves.new(f"GlassesRim_{side}", type='CURVE')
    curve_data.dimensions = '3D'
    curve_data.bevel_depth = 0.022
    curve_data.bevel_resolution = 6
    sp = curve_data.splines.new('POLY')
    sp.use_cyclic_u = True
    n_pts = 32
    pts = []
    for i in range(n_pts):
        ang = 2.0 * math.pi * i / n_pts
        ca, sa = math.cos(ang), math.sin(ang)
        # Superellipse exponent for rounded square wayfarer look
        ex = math.copysign(abs(ca) ** 0.58, ca) * hw
        ez = math.copysign(abs(sa) ** 0.58, sa) * hh
        # Slight upward wing at outer top corner
        if sx * ex > 0 and ez > 0:
            ex *= 1.08
            ez *= 1.05
        # Wrap slightly around face curvature
        ey = cy + 0.042 * ((cx + ex) ** 2)
        pts.append((cx + ex, ey, cz + ez, 1.0))
    sp.points.add(len(pts) - 1)
    for i, p in enumerate(pts):
        sp.points[i].co = p
    rim = bpy.data.objects.new(f"GlassesRim_{side}", curve_data)
    rim.data.materials.append(mat_glasses)
    scene.collection.objects.link(rim)
    parent_to_head(rim)

    # Subtle transparent lens inside rim (casts no shadow!)
    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.102, depth=0.008, location=(cx, cy + 0.015, cz), rotation=(math.pi / 2, 0, 0))
    lens = bpy.context.active_object
    lens.name = f"GlassesLens_{side}"
    lens.scale = (1.12, 0.96, 1.0)
    lens.data.materials.append(mat_lens)
    lens.visible_shadow = False
    parent_to_head(lens)

    # Temple arm reaching smoothly to ear
    tc = bpy.data.curves.new(f"GlassesTemple_{side}", type='CURVE')
    tc.dimensions = '3D'
    tc.bevel_depth = 0.018
    tc.bevel_resolution = 4
    tsp = tc.splines.new('BEZIER')
    tpts = [
        (sx * 0.285, -0.30, 0.405),
        (sx * 0.375, -0.14, 0.375),
        (sx * 0.390, 0.04, 0.335),
    ]
    tsp.bezier_points.add(len(tpts) - 1)
    for i, co in enumerate(tpts):
        bp = tsp.bezier_points[i]
        bp.co = co
        bp.handle_left_type = 'AUTO'
        bp.handle_right_type = 'AUTO'
    temple = bpy.data.objects.new(f"GlassesTemple_{side}", tc)
    temple.data.materials.append(mat_glasses)
    scene.collection.objects.link(temple)
    parent_to_head(temple)

build_glasses_rim("L", -1.0)
build_glasses_rim("R", 1.0)

# Glasses bridge between rims
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, -0.348, 0.392))
bridge = bpy.context.active_object
bridge.name = "GlassesBridge"
bridge.scale = (0.078, 0.036, 0.044)
bridge.data.materials.append(mat_glasses)
bev = bridge.modifiers.new("Bevel", 'BEVEL')
bev.width = 0.012
bev.segments = 3
parent_to_head(bridge)

# ==========================================
# 6. WILD CHUNKY SCULPTED ASH-BROWN HAIR (FULL VOLUME)
# ==========================================
# Base hair skull cap (covers back/top cleanly so zero bald spots from any angle!)
hair_cap = add_uv_sphere("HairCap", (0.0, 0.045, 0.378), (0.392, 0.355, 0.335), mat_hair_dark, segs=36, rings=26)
parent_to_head(hair_cap)

def add_hair_spike(name, pts, rad_base, mat=mat_hair):
    cd = bpy.data.curves.new(name, type='CURVE')
    cd.dimensions = '3D'
    cd.bevel_depth = rad_base
    cd.bevel_resolution = 6
    cd.resolution_u = 12
    cd.use_fill_caps = True
    sp = cd.splines.new('BEZIER')
    sp.bezier_points.add(len(pts) - 1)
    n = len(pts)
    for i, co in enumerate(pts):
        t = i / max(1, n - 1)
        bp = sp.bezier_points[i]
        bp.co = co
        bp.handle_left_type = 'AUTO'
        bp.handle_right_type = 'AUTO'
        # Chunky fluffy lock tapering smoothly to closed pointed tip
        bp.radius = max(0.03, (1.0 - t) ** 0.72 * 1.18)
    o = bpy.data.objects.new(name, cd)
    o.data.materials.append(mat)
    scene.collection.objects.link(o)
    parent_to_head(o)
    return o

# Thick layered sculpted locks sweeping organically across crown, sides & back
hair_spikes = [
    # Main front-top tousled crest (chunky layered)
    ([(-0.02, -0.15, 0.56), (-0.06, -0.12, 0.70), (-0.01, -0.06, 0.84)], 0.095, mat_hair),
    ([(-0.10, -0.15, 0.56), (-0.18, -0.10, 0.68), (-0.23, -0.03, 0.78)], 0.092, mat_hair),
    ([(0.06, -0.15, 0.56), (0.11, -0.10, 0.68), (0.14, -0.03, 0.76)], 0.088, mat_hair),
    ([(-0.18, -0.12, 0.53), (-0.30, -0.07, 0.64), (-0.39, -0.01, 0.71)], 0.088, mat_hair_dark),
    ([(-0.24, -0.08, 0.49), (-0.38, -0.04, 0.58), (-0.46, 0.02, 0.61)], 0.082, mat_hair),
    ([(0.16, -0.12, 0.54), (0.28, -0.08, 0.63), (0.37, -0.02, 0.66)], 0.085, mat_hair),
    ([(0.24, -0.08, 0.50), (0.37, -0.04, 0.57), (0.45, 0.02, 0.58)], 0.080, mat_hair_dark),
    # Mid-crown filling locks (eliminates gaps)
    ([(-0.08, 0.00, 0.60), (-0.15, 0.03, 0.74), (-0.18, 0.08, 0.83)], 0.105, mat_hair_dark),
    ([(0.04, 0.02, 0.60), (0.08, 0.05, 0.74), (0.12, 0.11, 0.80)], 0.102, mat_hair),
    ([(-0.18, 0.02, 0.57), (-0.31, 0.05, 0.68), (-0.39, 0.09, 0.72)], 0.098, mat_hair),
    ([(0.16, 0.02, 0.56), (0.30, 0.05, 0.66), (0.40, 0.10, 0.66)], 0.095, mat_hair_dark),
    ([(-0.28, 0.04, 0.50), (-0.41, 0.07, 0.54), (-0.48, 0.10, 0.50)], 0.085, mat_hair),
    # Side tufts framing temples above ears
    ([(-0.33, -0.02, 0.43), (-0.44, -0.01, 0.46), (-0.50, 0.02, 0.43)], 0.076, mat_hair),
    ([(-0.34, 0.08, 0.36), (-0.44, 0.10, 0.38), (-0.48, 0.13, 0.32)], 0.074, mat_hair_dark),
    ([(0.33, -0.02, 0.43), (0.44, -0.01, 0.47), (0.49, 0.02, 0.47)], 0.076, mat_hair),
    ([(0.34, 0.08, 0.36), (0.43, 0.10, 0.39), (0.47, 0.14, 0.33)], 0.074, mat_hair_dark),
    # Full overlapping back locks (seamless 090° & 180° views)
    ([(0.0, 0.14, 0.58), (0.0, 0.25, 0.69), (0.0, 0.33, 0.73)], 0.110, mat_hair),
    ([(-0.14, 0.15, 0.55), (-0.23, 0.27, 0.64), (-0.28, 0.35, 0.64)], 0.102, mat_hair_dark),
    ([(0.14, 0.15, 0.55), (0.23, 0.27, 0.64), (0.28, 0.35, 0.64)], 0.102, mat_hair_dark),
    ([(-0.24, 0.18, 0.44), (-0.35, 0.29, 0.48), (-0.40, 0.36, 0.44)], 0.092, mat_hair),
    ([(0.24, 0.18, 0.44), (0.35, 0.29, 0.48), (0.40, 0.36, 0.44)], 0.092, mat_hair),
    ([(0.0, 0.24, 0.42), (0.0, 0.36, 0.44), (0.0, 0.42, 0.34)], 0.105, mat_hair_dark),
    ([(-0.16, 0.23, 0.30), (-0.23, 0.35, 0.28), (-0.25, 0.39, 0.19)], 0.090, mat_hair),
    ([(0.16, 0.23, 0.30), (0.23, 0.35, 0.28), (0.25, 0.39, 0.19)], 0.090, mat_hair),
    ([(0.0, 0.25, 0.26), (0.0, 0.37, 0.22), (0.0, 0.39, 0.13)], 0.098, mat_hair_dark),
    ([(-0.08, 0.26, 0.34), (-0.12, 0.38, 0.34), (-0.13, 0.42, 0.24)], 0.088, mat_hair),
    ([(0.08, 0.26, 0.34), (0.12, 0.38, 0.34), (0.13, 0.42, 0.24)], 0.088, mat_hair),
    # Tiny sideburn tufts near ears
    ([(-0.34, -0.05, 0.34), (-0.36, -0.03, 0.26), (-0.35, 0.00, 0.19)], 0.048, mat_hair_dark),
    ([(0.34, -0.05, 0.34), (0.36, -0.03, 0.26), (0.35, 0.00, 0.19)], 0.048, mat_hair_dark),
]
for idx, (pts, rad, mat) in enumerate(hair_spikes):
    add_hair_spike(f"HairSpike_{idx:02d}", pts, rad, mat)

# ==========================================
# LIGHTING & CAMERA
# ==========================================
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

add_area_light("KeyLight", (-2.2, -3.5, 2.8), (0, 0, 1.0), energy=155.0, size=2.4, color=(1.0, 0.96, 0.92))
add_area_light("FillLight", (2.6, -2.6, 1.8), (0, 0, 1.0), energy=85.0, size=2.8, color=(0.94, 0.97, 1.0))
add_area_light("RimLight", (1.8, 3.2, 2.2), (0, 0, 1.05), energy=95.0, size=2.6, color=(1.0, 0.98, 0.95))

# Subtle ground contact shadow disc (only shadow-catcher? No, pure white matte floor at z=0)
bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=1.2, depth=0.005, location=(0.0, 0.0, -0.003))
floor = bpy.context.active_object
floor.name = "ShadowFloor"
mat_floor = bpy.data.materials.new("PureWhiteFloor")
fbsdf = mat_floor.node_tree.nodes.get("Principled BSDF")
fbsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
fbsdf.inputs["Roughness"].default_value = 0.95
fbsdf.inputs["Specular IOR Level"].default_value = 0.0
floor.data.materials.append(mat_floor)

cam_data = bpy.data.cameras.new("CharCam")
cam_data.type = 'ORTHO'
cam_data.ortho_scale = 2.15
cam = bpy.data.objects.new("CharCam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam

target = Vector((0.0, 0.0, 0.96))
cam.location = (0.0, -4.5, 0.96)
cam.rotation_euler = (target - cam.location).to_track_quat('-Z', 'Y').to_euler()
bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)
print(f"[Blender] Saved {BLEND_PATH}")

# Render 4 angles
views = [
    ("char_000.png", (0.0, -4.5, 0.96)),
    ("char_045.png", (3.15, -3.15, 1.15)),
    ("char_090.png", (4.5, 0.0, 0.96)),
    ("char_180.png", (0.0, 4.5, 0.96)),
]
for fname, loc in views:
    cam.location = loc
    cam.rotation_euler = (target - cam.location).to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = os.path.join(OUT_DIR, fname)
    bpy.ops.render.render(write_still=True)
    print(f"[Render] Saved {fname}")
'''


def run_blender_build() -> None:
    script_text = (
        BLENDER_TEMPLATE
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
    panels = [
        ("Original Ref", REF_PATH),
        ("Step 1 Boundary", STEP1_PATH),
        ("000° Front (3D)", ROOT / "char_000.png"),
        ("045° 3/4 (3D)", ROOT / "char_045.png"),
        ("090° Side (3D)", ROOT / "char_090.png"),
        ("180° Back (3D)", ROOT / "char_180.png"),
    ]
    pw, ph = 360, 450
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
    run_blender_build()
    stitch_master_proof()


if __name__ == "__main__":
    main()
