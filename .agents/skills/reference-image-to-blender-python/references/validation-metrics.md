# Progressive Compare & Validation Metrics

`compare_renders.py` computes an objective **overall score in [0, 1]** from five components:

```text
overall_score =
    0.30 * silhouette_iou
  + 0.25 * ssim_fg
  + 0.25 * color_score_lab      # max(0, 1 - mean_delta_e / 50)
  + 0.10 * luminance_similarity # 1 - |ref_lum - ren_lum|
  + 0.10 * depth_sanity_score   # 1.0 if volumetric, 0.0 if flat plane
```

## Thresholds

| Metric | Target | Warn | Hard Fail |
| :--- | :--- | :--- | :--- |
| Overall Score | `>= 0.90` | `0.75 – 0.89` | `< 0.75` |
| Silhouette IoU | `>= 0.88` | `0.70 – 0.87` | `< 0.70` |
| SSIM (foreground) | `>= 0.85` | `0.65 – 0.84` | `< 0.65` |
| Mean Lab ΔE | `<= 8.0` | `8.0 – 18.0` | `> 18.0` |
| Depth Ratio (`y / max(x, z)`) | `>= 0.30` | `0.15 – 0.29` (check `plan_roundness`) | `< 0.15` (flat plane!) |

## Repair Diagnostic Mapping
- Low `silhouette_iou` → refine `r(z)` profile curve points, cross-sections, aspect ratio, or instance positions/scales.
- Low `ssim_fg` → missing sub-parts, wrong blade/petal count, wrong curvature, or lighting contrast mismatch.
- High `mean_delta_e` → update sampled sRGB/hex color constants or material roughness/specular response.
- Low `luminance_similarity` → adjust key/fill/rim light energy ratio or light direction azimuth/elevation.
- `is_flat_plane == True` → hard reject; switch to volumetric lathe/loft/sweep/hull generator.
