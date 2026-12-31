# Blender 5.3.1 `bpy` Patterns

Best practices for generated `build_<asset>.py` scripts:

## 1. Clean Scene Setup
Always reset the scene deterministically when running standalone:
```python
import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = 'BLENDER_EEVEE'
scene.view_settings.view_transform = 'Standard'
scene.view_settings.look = 'None'
```

## 2. Named Constants at Top of File
```python
ASSET_NAME = "example_prop"
TOTAL_HEIGHT = 1.6
BASE_RADIUS = 0.22
TOP_RADIUS = 0.18
SEGMENTS = 32
COLOR_PRIMARY = (0.28, 0.56, 0.22, 1.0)
```

## 3. Volumetric Geometry via `bmesh`
- Prefer `bmesh` lofting, revolution/lathe profiles, beveled extrusions, and `SUBSURF` modifiers over stacking bare primitives.
- Always recalculate normals outward:
  ```python
  bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
  ```
- Apply smooth shading cleanly per-polygon (Blender 4.1+/5.x safe — never use deprecated `use_auto_smooth`).
  ```python
  for poly in mesh.polygons:
      poly.use_smooth = True
  ```

## 4. Materials
Use `Principled BSDF` with explicit RGBA, roughness, and metallic values:
```python
mat = bpy.data.materials.new(name=name)
mat.use_nodes = True
bsdf = mat.node_tree.nodes.get("Principled BSDF")
if bsdf:
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = roughness
```

## 5. Parent All Asset Meshes Under One Root Empty
Putting every part under a single root `Empty` named `ASSET_NAME` makes exporting, transforming, and measuring bounding boxes trivial.
