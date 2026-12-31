#!/usr/bin/env python3
"""Stitch reference image and Blender render views into a single labeled comparison sheet."""

from __future__ import annotations

import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def fit_tile(img: Image.Image, tile_size: int = 384, bg=(242, 242, 245, 255)) -> Image.Image:
    canvas = Image.new("RGBA", (tile_size, tile_size), bg)
    rgba = img.convert("RGBA")
    rgba.thumbnail((tile_size - 24, tile_size - 48), Image.Resampling.LANCZOS)
    x = (tile_size - rgba.width) // 2
    y = 32 + (tile_size - 40 - rgba.height) // 2
    canvas.alpha_composite(rgba, (x, y))
    return canvas


def stitch(reference_path: Path | None, renders_dir: Path, output_path: Path, tile_size: int = 384) -> None:
    entries: list[tuple[str, Path]] = []
    if reference_path and reference_path.exists():
        entries.append(("REFERENCE", reference_path))
    for name in ["front", "three_quarter", "side", "back", "clay"]:
        p = renders_dir / f"{name}.png"
        if p.exists():
            entries.append((name.upper().replace("_", " "), p))

    if not entries:
        raise FileNotFoundError(f"No images found to stitch from {renders_dir}")

    cols = 3
    rows = (len(entries) + cols - 1) // cols
    sheet = Image.new("RGBA", (cols * tile_size, rows * tile_size), (230, 232, 236, 255))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for idx, (label, path) in enumerate(entries):
        r, c = divmod(idx, cols)
        tile = fit_tile(Image.open(path), tile_size=tile_size)
        ox, oy = c * tile_size, r * tile_size
        sheet.alpha_composite(tile, (ox, oy))
        draw.rectangle([ox, oy, ox + tile_size, oy + 26], fill=(32, 36, 44, 235))
        draw.text((ox + 10, oy + 7), label, fill=(245, 247, 250, 255), font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.convert("RGB").save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a comparison sheet from reference and rendered views.")
    parser.add_argument("--reference", type=Path, default=None, help="Optional reference image path.")
    parser.add_argument("--renders-dir", required=True, type=Path, help="Directory with front/three_quarter/side/back/clay PNGs.")
    parser.add_argument("--output", required=True, type=Path, help="Output PNG path.")
    parser.add_argument("--tile-size", type=int, default=384, help="Tile width/height in pixels.")
    args = parser.parse_args()

    stitch(args.reference, args.renders_dir, args.output, tile_size=args.tile_size)
    print(f"Saved comparison sheet to {args.output}")


if __name__ == "__main__":
    main()
