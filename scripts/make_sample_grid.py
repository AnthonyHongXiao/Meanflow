#!/usr/bin/env python3
"""Build the four-column comparison panel from the retained raw PNG samples."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


METHODS = (
    ("meanflow", "MeanFlow | FID 5.7847 | IS 8.8475"),
    ("bellman1", "Bellman 1.0 | FID 5.7972 | IS 8.8435"),
    ("bellman2", "Bellman 2.0 | FID 5.7258 | IS 8.8530"),
    ("bellman3", "Bellman 3.0 | FID 5.6728 | IS 8.8584"),
)
SCALE = 4
TILE = 32 * SCALE
BLOCK_SIDE = 4
GAP = 16
HEADER = 48


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "samples" / "2026-09-01_seed11"
    width = len(METHODS) * BLOCK_SIDE * TILE + (len(METHODS) - 1) * GAP
    height = HEADER + BLOCK_SIDE * TILE
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=18)

    for method_index, (folder, label) in enumerate(METHODS):
        block_x = method_index * (BLOCK_SIDE * TILE + GAP)
        label_box = draw.textbbox((0, 0), label, font=font)
        label_width = label_box[2] - label_box[0]
        draw.text(
            (block_x + (BLOCK_SIDE * TILE - label_width) / 2, 10),
            label,
            fill="black",
            font=font,
        )
        paths = sorted((root / folder).glob("*.png"))
        if len(paths) != BLOCK_SIDE**2:
            raise RuntimeError(f"expected 16 samples in {root / folder}, got {len(paths)}")
        for sample_index, path in enumerate(paths):
            image = Image.open(path).convert("RGB").resize((TILE, TILE), Image.Resampling.NEAREST)
            row, col = divmod(sample_index, BLOCK_SIDE)
            canvas.paste(image, (block_x + col * TILE, HEADER + row * TILE))

    output = root / "comparison_4column.png"
    canvas.save(output, optimize=True)
    print(output)


if __name__ == "__main__":
    main()
