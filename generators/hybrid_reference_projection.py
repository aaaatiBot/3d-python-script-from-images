"""Mode C: Hybrid reference-projected 3D character/asset generator (scaffold).

Will combine a sculpted volumetric 3D base mesh with UV-projected reference
artwork albedo, separate movable facial parts, and optional cartoon outline.
"""

from __future__ import annotations

from pathlib import Path


def build_hybrid_asset(reference_image: Path, asset_spec: Path, depth_scale: float = 0.45):
    raise NotImplementedError(
        "Mode C hybrid reference projection will be implemented with your first character/artwork workflow."
    )
