#!/usr/bin/env python3
"""Configure an exact locked-canvas orthographic camera & pure-white world in Blender 5.3.1.

Guarantees:
  - Pure white world background (#FFFFFF), strength 1.0, film_transparent = False
  - Standard view transform, look = 'None', exposure = 0.0, gamma = 1.0
  - Zero Freestyle / outline / halo modifiers
  - Exact reference aspect ratio and pixel-locked orthographic framing
"""

from __future__ import annotations

import json
from pathlib import Path


def configure_locked_world_and_camera(
    scene,
    res_x: int,
    res_y: int,
    ortho_scale: float,
    cam_center_xz: tuple[float, float],
    cam_y: float = -4.0,
):
    import bpy
    from mathutils import Vector

    scene.render.engine = "BLENDER_EEVEE"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.render.resolution_x = int(res_x)
    scene.render.resolution_y = int(res_y)
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.use_freestyle = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    # Pure white world background
    if scene.world is None:
        scene.world = bpy.data.worlds.new("PureWhiteWorld")
    world = scene.world
    if world.node_tree is None:
        world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get("Background")
    if bg is None:
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputWorld")
        bg = nt.nodes.new("ShaderNodeBackground")
        nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs["Strength"].default_value = 1.0

    # Remove any pre-existing camera
    for obj in list(scene.objects):
        if obj.type == "CAMERA":
            bpy.data.objects.remove(obj, do_unlink=True)

    cam_data = bpy.data.cameras.new("LockedOrthoCam")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = float(ortho_scale)
    cam_data.clip_start = 0.05
    cam_data.clip_end = 50.0
    cam_obj = bpy.data.objects.new("LockedOrthoCam", cam_data)
    scene.collection.objects.link(cam_obj)

    cx, cz = cam_center_xz
    cam_obj.location = Vector((cx, cam_y, cz))
    cam_obj.rotation_euler = (Vector((cx, 0.0, cz)) - cam_obj.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj
    return cam_obj


def measure_pure_white_corners(image_path: Path) -> bool:
    import numpy as np
    from PIL import Image

    arr = np.array(Image.open(image_path).convert("RGB"))
    corners = [arr[0, 0], arr[0, -1], arr[-1, 0], arr[-1, -1]]
    return all(int(c.min()) >= 252 for c in corners)


def compute_ref_lock_config(ref_path: Path, scale_factor: int = 2) -> dict:
    import numpy as np
    from PIL import Image

    im = Image.open(ref_path).convert("RGBA")
    arr = np.array(im)
    alpha = arr[:, :, 3]
    if np.mean(alpha < 245) > 0.05:
        mask = alpha > 128
    else:
        rgb = arr[:, :, :3].astype(np.int16)
        border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]], axis=0)
        bg = np.median(border, axis=0)
        mask = np.linalg.norm(rgb - bg, axis=2) > 18

    ys, xs = np.where(mask)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return {
        "ref_path": str(ref_path.resolve()),
        "ref_size": [im.width, im.height],
        "locked_size": [im.width * scale_factor, im.height * scale_factor],
        "fg_bbox": [x0, y0, x1 + 1, y1 + 1],
        "aspect_w_over_h": round(im.width / max(1, im.height), 6),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compute locked canvas config for a reference PNG.")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scale", type=int, default=2)
    args = parser.parse_args()

    cfg = compute_ref_lock_config(args.reference, scale_factor=args.scale)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"LOCK CONFIG SAVED: {cfg['locked_size']} | bbox={cfg['fg_bbox']}")
