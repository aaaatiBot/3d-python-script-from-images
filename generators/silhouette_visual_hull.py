"""Mode B: Silhouette / visual-hull inflation generator (scaffold).

Will consume front and optional side binary alpha masks to construct a smooth,
volumetric 3D mesh with real depth and UV projection.
"""

from __future__ import annotations

from pathlib import Path


def build_from_silhouettes(front_mask: Path, side_mask: Path | None = None, depth_scale: float = 0.45):
    raise NotImplementedError(
        "Mode B silhouette/visual-hull inflation will be implemented with your first front+side reference workflow."
    )
