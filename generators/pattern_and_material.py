"""Universal procedural material & studio lighting helpers (`pattern_and_material`).

Compatible with Blender 5.3.1 (avoids deprecated Material.use_nodes assignment when nodes already exist).
"""

from __future__ import annotations

import math


def hex_to_linear_rgba(hex_color: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0

    def to_lin(c: float) -> float:
        return ((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92

    return (to_lin(r), to_lin(g), to_lin(b), alpha)


def make_surface_material(
    name: str,
    hex_color: str,
    roughness: float = 0.55,
    metallic: float = 0.0,
    coat_weight: float = 0.0,
    noise_variation: float = 0.04,
    noise_scale: float = 18.0,
):
    import bpy

    mat = bpy.data.materials.new(name=name)
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    bsdf = nodes.get("Principled BSDF")
    if bsdf is None:
        nodes.clear()
        out = nodes.new("ShaderNodeOutputMaterial")
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    base = hex_to_linear_rgba(hex_color)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat_weight

    if noise_variation > 0.0:
        tex_coord = nodes.new("ShaderNodeTexCoord")
        noise = nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = noise_scale
        noise.inputs["Detail"].default_value = 4.0
        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        dark = (max(0.0, base[0] * (1.0 - noise_variation)), max(0.0, base[1] * (1.0 - noise_variation)), max(0.0, base[2] * (1.0 - noise_variation)), 1.0)
        light = (min(1.0, base[0] * (1.0 + noise_variation)), min(1.0, base[1] * (1.0 + noise_variation)), min(1.0, base[2] * (1.0 + noise_variation)), 1.0)
        mix.inputs[6].default_value = dark
        mix.inputs[7].default_value = light
        links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])
        links.new(noise.outputs["Fac"], mix.inputs[0])
        links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = base

    return mat


def make_vertex_color_material(
    name: str,
    roughness: float = 0.52,
    subsurface_weight: float = 0.18,
    attr_name: str = "Col",
):
    """Create a velvety Principled BSDF material driven by per-blade vertex colors."""
    import bpy

    mat = bpy.data.materials.new(name=name)
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links
    bsdf = nodes.get("Principled BSDF")
    if bsdf is None:
        nodes.clear()
        out = nodes.new("ShaderNodeOutputMaterial")
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    attr = nodes.new("ShaderNodeAttribute")
    attr.attribute_name = attr_name
    links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = subsurface_weight
    return mat


def setup_studio_lighting(
    scene,
    center=(0.0, 0.0, 0.5),
    scale: float = 1.0,
    azimuth_deg: float = -30.0,
    elevation_deg: float = 38.0,
    key_energy: float = 180.0,
):
    import bpy
    from mathutils import Vector

    target = Vector(center)
    d = scale * 2.6

    def add_area(name: str, loc: Vector, energy: float, size: float):
        data = bpy.data.lights.new(name=name, type="AREA")
        data.energy = energy
        data.size = size
        obj = bpy.data.objects.new(name=name, object_data=data)
        scene.collection.objects.link(obj)
        obj.location = loc
        obj.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
        return obj

    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    key_loc = target + Vector((math.sin(az) * math.cos(el) * d, -math.cos(az) * math.cos(el) * d, math.sin(el) * d))
    fill_loc = target + Vector((-math.sin(az) * d * 0.9, -d * 0.7, d * 0.35))
    rim_loc = target + Vector((0.0, d * 0.95, d * 0.65))

    add_area("StudioKey", key_loc, key_energy * (scale ** 2), size=scale * 1.9)
    add_area("StudioFill", fill_loc, key_energy * 0.48 * (scale ** 2), size=scale * 2.4)
    add_area("StudioRim", rim_loc, key_energy * 0.62 * (scale ** 2), size=scale * 1.6)
