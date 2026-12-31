#!/usr/bin/env python3
"""Stitch reference PNG, progressive iteration renders, multi-view proofs, and diff heatmaps into a progress sheet."""

from __future__ import annotations

import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def make_tile(img_path: Path, size: int = 384, bg=(250, 250, 252, 255)) -> Image.Image:
    canvas = Image.new("RGBA", (size, size), bg)
    im = Image.open(img_path).convert("RGBA")
    im.thumbnail((size - 24, size - 48), Image.Resampling.LANCZOS)
    ox = (size - im.width) // 2
    oy = 32 + (size - 40 - im.height) // 2
    canvas.alpha_composite(im, (ox, oy))
    return canvas


def stitch(entries: list[tuple[str, Path]], output_path: Path, tile_size: int = 384, cols: int = 4) -> None:
    valid = [(label, p) for label, p in entries if p.exists()]
    if not valid:
        raise FileNotFoundError("No valid images found for progress sheet.")
    rows = (len(valid) + cols - 1) // cols
    sheet = Image.new("RGBA", (cols * tile_size, rows * tile_size), (232, 234, 238, 255))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for idx, (label, path) in enumerate(valid):
        r, c = divmod(idx, cols)
        ox, oy = c * tile_size, r * tile_size
        sheet.alpha_composite(make_tile(path, size=tile_size), (ox, oy))
        draw.rectangle([ox, oy, ox + tile_size, oy + 26], fill=(28, 32, 40, 240))
        draw.text((ox + 10, oy + 7), label, fill=(246, 248, 252, 255), font=font)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.convert("RGB").save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stitch labeled progress sheet from reference + stages + heatmaps.")
    parser.add_argument("--tile", action="append", required=True, help="LABEL=PATH entry (repeatable).")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tile-size", type=int, default=384)
    parser.add_argument("--cols", type=int, default=4)
    args = parser.parse_args()

    entries = []
    for item in args.tile:
        label, path_str = item.split("=", 1)
        entries.append((label.strip(), Path(path_str.strip())))
    stitch(entries, args.output, tile_size=args.tile_size, cols=args.cols)
    print(f"Saved progress sheet to {args.output}")


if __name__ == "__main__":
    main()
