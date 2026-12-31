# Validation Metrics

`validate_silhouette.py` evaluates every asset objectively:

## 1. Depth Ratio (True 3D Check)
Computed from `mesh_metrics.json`:
```text
depth_ratio = depth_y / max(width_x, height_z, 1e-6)
```
- **PASS:** `depth_ratio >= 0.30` (genuinely volumetric 3D)
- **WARN:** `0.15 <= depth_ratio < 0.30` (thin/relief object — verify if intentional)
- **FAIL:** `depth_ratio < 0.15` (flat plane / billboard detected)

## 2. Silhouette IoU (Intersection over Union)
Compares the normalized, centered bounding-box alpha mask of:
- Reference foreground mask (`<asset>_mask.png`)
- Rendered front view alpha (`renders/front.png`)

```text
IoU = |Ref ∩ Render| / |Ref ∪ Render|
```
- **PASS:** `IoU >= 0.75`
- **WARN:** `0.55 <= IoU < 0.75`
- **FAIL:** `IoU < 0.55`

## 3. Aspect Ratio Error
```text
aspect_error = |ref_aspect - render_aspect| / max(ref_aspect, 1e-6)
```
- **PASS:** `<= 0.15` (15%)
- **WARN:** `0.15 < err <= 0.30`
- **FAIL:** `> 0.30`
