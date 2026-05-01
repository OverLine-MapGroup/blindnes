"""
BeyondColor — Pattern Renderer

Applies geometric double-coding patterns to specific SAM mask regions.
Unlike the simple MVP (whole-image overlay), this places patterns
only within the exact segmented areas — bars, regions, chart elements.

Pattern catalogue:
  diagonal_stripes  → red regions
  dots              → green regions
  crosshatch        → blue / cyan regions
  checkerboard      → yellow regions
  horizontal_lines  → orange regions
  vertical_lines    → purple regions
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from segmenter import ColoredSegment


# ── Tile factories (same as double_coding.py but standalone) ──────────────────

def _tile_diagonal_stripes(tile: int, color: tuple, opacity: int) -> Image.Image:
    size = tile * 2
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    c = (*color, opacity)
    for i in range(-size, size * 2, tile):
        draw.line([(i, size), (i + size, 0)], fill=c, width=2)
        draw.line([(i + size, size), (i + size * 2, 0)], fill=c, width=2)
    return img.crop((0, 0, tile, tile))


def _tile_dots(tile: int, color: tuple, opacity: int) -> Image.Image:
    img = Image.new("RGBA", (tile, tile), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    r = max(1, tile // 5)
    cx, cy = tile // 2, tile // 2
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(*color, opacity))
    return img


def _tile_crosshatch(tile: int, color: tuple, opacity: int) -> Image.Image:
    img = Image.new("RGBA", (tile, tile), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    c = (*color, opacity)
    mid = tile // 2
    draw.line([(0, mid), (tile, mid)], fill=c, width=1)
    draw.line([(mid, 0), (mid, tile)], fill=c, width=1)
    # diagonal cross
    draw.line([(0, 0), (tile, tile)], fill=c, width=1)
    draw.line([(tile, 0), (0, tile)], fill=c, width=1)
    return img


def _tile_checkerboard(tile: int, color: tuple, opacity: int) -> Image.Image:
    half = tile // 2
    img = Image.new("RGBA", (tile, tile), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    c = (*color, opacity)
    draw.rectangle([0, 0, half - 1, half - 1], fill=c)
    draw.rectangle([half, half, tile - 1, tile - 1], fill=c)
    return img


def _tile_horizontal_lines(tile: int, color: tuple, opacity: int) -> Image.Image:
    img = Image.new("RGBA", (tile, tile), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    mid = tile // 2
    draw.line([(0, mid), (tile, mid)], fill=(*color, opacity), width=2)
    return img


def _tile_vertical_lines(tile: int, color: tuple, opacity: int) -> Image.Image:
    img = Image.new("RGBA", (tile, tile), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    mid = tile // 2
    draw.line([(mid, 0), (mid, tile)], fill=(*color, opacity), width=2)
    return img


TILE_FACTORIES = {
    "diagonal_stripes": _tile_diagonal_stripes,
    "dots":             _tile_dots,
    "crosshatch":       _tile_crosshatch,
    "checkerboard":     _tile_checkerboard,
    "horizontal_lines": _tile_horizontal_lines,
    "vertical_lines":   _tile_vertical_lines,
}


def _make_tiled_pattern(
    width: int,
    height: int,
    pattern: str,
    color: tuple,
    opacity: int,
    tile_size: int,
) -> Image.Image:
    """Create a full-size tiled pattern image."""
    tile = TILE_FACTORIES[pattern](tile_size, color, opacity)
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    for y in range(0, height, tile.height):
        for x in range(0, width, tile.width):
            layer.paste(tile, (x, y))
    return layer


# ── Main renderer ─────────────────────────────────────────────────────────────

def render_patterns_on_segments(
    image: Image.Image,
    segments: list[ColoredSegment],
    pattern_opacity: int = 160,
    tile_size: int = 14,
    stroke_outline: bool = True,
    outline_opacity: int = 180,
) -> Image.Image:
    """
    Apply double-coding patterns to specific segmented regions.

    Each segment gets the pattern corresponding to its detected color.
    Patterns are applied ONLY within the SAM mask boundary.

    Args:
        image:            PIL Image (the figure, RGB or RGBA)
        segments:         list of ColoredSegment from SAM segmenter
        pattern_opacity:  pattern fill opacity (0-255)
        tile_size:        repeating tile size in pixels
        stroke_outline:   draw a thin outline around each segment
        outline_opacity:  outline opacity

    Returns:
        PIL Image with double-coding overlaid
    """
    w, h = image.size
    result = image.convert("RGBA").copy()

    for seg in segments:
        if seg.pattern not in TILE_FACTORIES:
            continue

        # Build full-size pattern layer
        pattern_layer = _make_tiled_pattern(
            w, h,
            seg.pattern,
            seg.pattern_color,
            pattern_opacity,
            tile_size,
        )

        # Mask it: zero out alpha outside this segment
        mask_arr   = seg.mask.astype(np.uint8) * 255       # H×W uint8
        mask_pil   = Image.fromarray(mask_arr, mode="L")
        pattern_layer.putalpha(mask_pil)

        # Blend the masked pattern on top of result
        result = Image.alpha_composite(result, pattern_layer)

        # Optional: draw thin segment outline
        if stroke_outline:
            _draw_segment_outline(result, seg.mask, seg.pattern_color, outline_opacity)

    return result


def _draw_segment_outline(
    image: Image.Image,
    mask: np.ndarray,
    color: tuple,
    opacity: int,
) -> None:
    """Draw a thin outline around a binary mask (in-place)."""
    import cv2

    mask_u8 = mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    for cnt in contours:
        pts = [tuple(p[0]) for p in cnt]
        if len(pts) > 2:
            pts.append(pts[0])  # close the contour
            draw.line(pts, fill=(*color, opacity), width=2)

    # Composite outline on image (in-place by writing back pixels)
    combined = Image.alpha_composite(image, overlay)
    image.paste(combined)
