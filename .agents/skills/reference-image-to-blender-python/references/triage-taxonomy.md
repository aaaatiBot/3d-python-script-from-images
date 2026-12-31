# Universal Semantic + Geometric Triage Taxonomy

Classify every cropped part independently — **never** assume object category names in core logic.

## Geometric Symmetry & Structure Signals

| Triage Class | Observable Signals | Primary Generator |
| :--- | :--- | :--- |
| `rotational_lathe` | High bilateral symmetry (`>= 0.80`), smooth monotonic/curved width profile `r(z)`, vessel/wheel/bottle/lamp-like silhouette | `generators/lathe_revolve.py` |
| `organic_loft` | Non-circular cross-section, smooth curved outline, moderate symmetry | `generators/loft_sections.py` |
| `tubular_sweep` | High aspect/slenderness, curved centerline skeleton, near-constant thickness | `generators/sweep_curve.py` |
| `radial_array` | Repeating lobes/petals/spokes/teeth arranged around a central centroid (`N >= 3`) | `generators/radial_array.py` |
| `extruded_profile` | Distinct closed 2D outline with mostly uniform thickness (blades, leaves, signs, panels) | `generators/extrude_profile.py` |
| `hard_surface` | Crisp straight edges, 90°/45° corners, planar faces, low curvature | `generators/hard_surface_blocks.py` |
| `organic_remesh` | Irregular organic blobs with low symmetry and no clear sweep/lathe axis | `generators/organic_remesh.py` |
| `articulated_character` | Hierarchical torso/head/limbs + distinct facial features | `generators/facial_or_articulated.py` |
| `hybrid_projection` | Richly painted 2D artwork/patterns that pure procedural shaders cannot reproduce faithfully | `generators/hybrid_projection_mode.py` |

## Recursive `scene_graph.json` Schema

```json
{
  "schema_version": "1.0",
  "asset_name": "example_asset",
  "layout": "single_object | multi_object | turnaround_or_grid",
  "lighting": {
    "estimated_direction": "upper_left",
    "azimuth_deg": -35.0,
    "elevation_deg": 42.0
  },
  "root": {
    "id": "root",
    "node_type": "assembly",
    "triage_class": "composite",
    "bbox_norm": [0.0, 0.0, 1.0, 1.0],
    "children": [
      {
        "id": "primary_body",
        "node_type": "atomic_part",
        "triage_class": "rotational_lathe",
        "generator": "lathe_revolve",
        "material": { "hex": "#2D5DA8", "finish": "glossy", "roughness": 0.22 },
        "params": {}
      },
      {
        "id": "repeated_cluster",
        "node_type": "instanced_assembly",
        "triage_class": "radial_array",
        "archetype_id": "radial_unit_A",
        "instances": [
          { "centroid_norm": [0.42, 0.22], "scale": 1.0, "rotation_deg": 12.0, "tilt_deg": 18.0, "z_order": 2, "color_override": "#E86A7A" }
        ]
      }
    ]
  }
}
```
