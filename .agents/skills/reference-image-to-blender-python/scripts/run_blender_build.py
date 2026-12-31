#!/usr/bin/env python3
"""Run a Blender Python build script headless, save .blend, measure 3D bounds, and render standard views."""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

DEFAULT_BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe"

WRAPPER_TEMPLATE = r'''
import bpy
import json
import math
import runpy
import sys
from mathutils import Vector
from pathlib import Path

asset_script = Path(r"""{asset_script}""")
output_dir = Path(r"""{output_dir}""")
asset_name = r"""{asset_name}"""
resolution = int({resolution})

renders_dir = output_dir / "renders"
renders_dir.mkdir(parents=True, exist_ok=True)

# 1. Execute asset build script
runpy.run_path(str(asset_script), run_name="__main__")

scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.view_settings.view_transform = 'Standard'
scene.view_settings.look = 'None'
scene.render.resolution_x = resolution
scene.render.resolution_y = resolution
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'
scene.render.film_transparent = True

# 2. Measure mesh objects
mesh_objs = [obj for obj in scene.objects if obj.type == 'MESH' and not obj.hide_render]
if not mesh_objs:
    raise RuntimeError("No renderable mesh objects were created by " + str(asset_script))

depsgraph = bpy.context.evaluated_depsgraph_get()
mins = Vector((float('inf'), float('inf'), float('inf')))
maxs = Vector((float('-inf'), float('-inf'), float('-inf')))
total_verts = 0
total_faces = 0

for obj in mesh_objs:
    eval_obj = obj.evaluated_get(depsgraph)
    mesh = eval_obj.to_mesh()
    total_verts += len(mesh.vertices)
    total_faces += len(mesh.polygons)
    eval_obj.to_mesh_clear()
    for corner in obj.bound_box:
        world_pt = obj.matrix_world @ Vector(corner)
        mins.x = min(mins.x, world_pt.x)
        mins.y = min(mins.y, world_pt.y)
        mins.z = min(mins.z, world_pt.z)
        maxs.x = max(maxs.x, world_pt.x)
        maxs.y = max(maxs.y, world_pt.y)
        maxs.z = max(maxs.z, world_pt.z)

dims = maxs - mins
center = (mins + maxs) * 0.5
max_dim = max(dims.x, dims.y, dims.z, 1e-6)
depth_ratio = dims.y / max(dims.x, dims.z, 1e-6)

metrics = {{
    "asset_name": asset_name,
    "mesh_count": len(mesh_objs),
    "total_vertices": total_verts,
    "total_faces": total_faces,
    "bbox_min": [round(mins.x, 4), round(mins.y, 4), round(mins.z, 4)],
    "bbox_max": [round(maxs.x, 4), round(maxs.y, 4), round(maxs.z, 4)],
    "dimensions": {{"x": round(dims.x, 4), "y": round(dims.y, 4), "z": round(dims.z, 4)}},
    "center": [round(center.x, 4), round(center.y, 4), round(center.z, 4)],
    "depth_ratio": round(depth_ratio, 4),
    "is_flat_plane": bool(depth_ratio < 0.15),
}}

(output_dir / "mesh_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

# 3. Studio lighting & camera rig
def ensure_light(name, ltype, loc, energy, rot=(0.0, 0.0, 0.0), size=2.0):
    data = bpy.data.lights.new(name=name, type=ltype)
    data.energy = energy
    if hasattr(data, "size"):
        data.size = size
    obj = bpy.data.objects.new(name=name, object_data=data)
    scene.collection.objects.link(obj)
    obj.location = loc
    obj.rotation_euler = rot
    return obj

if not any(o.type == 'LIGHT' for o in scene.objects):
    d = max_dim * 2.5
    ensure_light("KeyLight", "AREA", (center.x + d, center.y - d, center.z + d * 1.1), 160 * (max_dim ** 2), size=max_dim * 1.8)
    ensure_light("FillLight", "AREA", (center.x - d, center.y - d * 0.6, center.z + d * 0.4), 70 * (max_dim ** 2), size=max_dim * 2.2)
    ensure_light("RimLight", "AREA", (center.x, center.y + d, center.z + d * 0.8), 110 * (max_dim ** 2), size=max_dim * 1.5)

cam_data = bpy.data.cameras.new(name="ValidationCam")
cam_data.lens = 50.0
cam_obj = bpy.data.objects.new(name="ValidationCam", object_data=cam_data)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

def aim_at(obj, target):
    direction = target - obj.location
    rot_quat = direction.to_track_quat('-Z', 'Y')
    obj.rotation_euler = rot_quat.to_euler()

dist = max_dim * 2.8
views = {{
    "front": (center.x, center.y - dist, center.z),
    "three_quarter": (center.x + dist * 0.68, center.y - dist * 0.68, center.z + dist * 0.34),
    "side": (center.x + dist, center.y, center.z),
    "back": (center.x, center.y + dist, center.z),
}}

# Save .blend before clay override
blend_path = output_dir / f"{{asset_name}}.blend"
bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

# Render textured views
for view_name, loc in views.items():
    cam_obj.location = Vector(loc)
    aim_at(cam_obj, center)
    scene.render.filepath = str(renders_dir / f"{{view_name}}.png")
    bpy.ops.render.render(write_still=True)

# Render clay 3/4 view
clay_mat = bpy.data.materials.new(name="__ValidationClay__")
clay_mat.use_nodes = True
bsdf = clay_mat.node_tree.nodes.get("Principled BSDF")
if bsdf:
    bsdf.inputs["Base Color"].default_value = (0.72, 0.72, 0.74, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.65

saved_mats = {{}}
for obj in mesh_objs:
    saved_mats[obj.name] = list(obj.data.materials)
    obj.data.materials.clear()
    obj.data.materials.append(clay_mat)

cam_obj.location = Vector(views["three_quarter"])
aim_at(cam_obj, center)
scene.render.filepath = str(renders_dir / "clay.png")
bpy.ops.render.render(write_still=True)

# Restore original materials
for obj in mesh_objs:
    obj.data.materials.clear()
    for m in saved_mats[obj.name]:
        obj.data.materials.append(m)

print(f"BUILD_OK: {{blend_path}} | dims={{metrics['dimensions']}} | depth_ratio={{metrics['depth_ratio']}}")
'''


def find_blender(explicit: str | None) -> str:
    if explicit and Path(explicit).exists():
        return explicit
    env = os.environ.get("BLENDER_PATH")
    if env and Path(env).exists():
        return env
    if Path(DEFAULT_BLENDER).exists():
        return DEFAULT_BLENDER
    raise FileNotFoundError(
        "Blender executable not found. Pass --blender or set BLENDER_PATH."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute a Blender Python script headless and render standard views.")
    parser.add_argument("--script", required=True, type=Path, help="Path to build_<asset>.py.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Output directory for .blend, metrics, and renders.")
    parser.add_argument("--asset-name", required=True, help="Asset name for output files.")
    parser.add_argument("--resolution", type=int, default=512, help="Square render resolution in pixels.")
    parser.add_argument("--blender", default=None, help="Path to blender.exe.")
    args = parser.parse_args()

    blender_exe = find_blender(args.blender)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    wrapper_code = WRAPPER_TEMPLATE.format(
        asset_script=str(args.script.resolve()),
        output_dir=str(args.output_dir.resolve()),
        asset_name=args.asset_name,
        resolution=args.resolution,
    )

    with tempfile.NamedTemporaryFile("w", suffix="_img2bpy_runner.py", delete=False, encoding="utf-8") as tmp:
        tmp.write(wrapper_code)
        tmp_path = Path(tmp.name)

    try:
        cmd = [blender_exe, "--background", "--python", str(tmp_path)]
        proc = subprocess.run(cmd, check=True)
        raise SystemExit(proc.returncode)
    finally:
        tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
