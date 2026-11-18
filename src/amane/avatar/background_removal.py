"""Background Removal Service for Amane Desktop Companion Avatar.

Provides high-quality, non-destructive background removal tailored for anime artwork:
- Topological boundary-connected flood fill: Flood fills only background regions
  connected to the image exterior borders (top, bottom, left, right).
- Internal feature preservation: Strictly preserves white clothing, chef jackets,
  white hair highlights, light skin tones, and eyes enclosed by artwork lineart.
- Alpha feathering: Soft transition band along the silhouette boundary to prevent
  jagged or stair-stepped edges.
- Edge defringing / de-contamination: Unmixes background color from edge pixels to
  eliminate white halo/fringing artifacts on dark desktop backgrounds.
- Byte fidelity guarantee: Never modifies or overwrites the original source image asset.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

logger = logging.getLogger(__name__)


def detect_background_color(img: Image.Image) -> tuple[int, int, int]:
    """Estimate dominant background color by sampling the image perimeter borders."""
    rgb = img.convert("RGB")
    w, h = rgb.size

    border_samples: list[tuple[int, int, int]] = []
    step_x = max(1, w // 40)
    step_y = max(1, h // 40)

    # Sample top and bottom borders
    for x in range(0, w, step_x):
        border_samples.append(rgb.getpixel((x, 0)))
        border_samples.append(rgb.getpixel((x, h - 1)))

    # Sample left and right borders
    for y in range(0, h, step_y):
        border_samples.append(rgb.getpixel((0, y)))
        border_samples.append(rgb.getpixel((w - 1, y)))

    # Compute median color of border samples
    samples_arr = np.array(border_samples, dtype=np.float32)
    median_color = np.median(samples_arr, axis=0)
    return (int(median_color[0]), int(median_color[1]), int(median_color[2]))


def remove_background(
    img: Image.Image,
    color_tolerance: float = 35.0,
    feather_radius: float = 0.9,
    defringe: bool = True,
) -> Image.Image:
    """Non-destructively remove background from character artwork.

    Uses topological boundary-connected seed propagation starting exclusively from
    the perimeter edges. Any white or light regions enclosed inside the character
    (e.g., white chef jackets, clothing, ribbons, hair highlights, teeth, eyes)
    remain 100% opaque (alpha = 255).

    Args:
        img: Input PIL Image (RGB or RGBA).
        color_tolerance: Euclidean RGB distance threshold for background connectivity.
        feather_radius: Radius for soft edge anti-aliasing.
        defringe: If True, decontaminates edge pixels to eliminate white halos.

    Returns:
        RGBA Image with transparent background.
    """
    orig_rgba = img.convert("RGBA")
    w, h = orig_rgba.size
    if w <= 0 or h <= 0:
        return orig_rgba

    rgb_img = img.convert("RGB")
    arr = np.array(rgb_img, dtype=np.float32)

    # 1. Detect background color from perimeter
    bg_color_tuple = detect_background_color(rgb_img)
    bg_color = np.array(bg_color_tuple, dtype=np.float32)

    # 2. Compute Euclidean color distance from estimated background
    diff = np.sqrt(np.sum((arr - bg_color) ** 2, axis=2))
    cand_bg = (diff < color_tolerance).astype(np.uint8)

    # 3. Topological seed propagation from perimeter borders
    # Embed in padded mask to allow multi-corner seed propagation
    pad_mask = Image.new("L", (w + 2, h + 2), 0)
    cand_mask_img = Image.fromarray(cand_bg * 255, mode="L")
    pad_mask.paste(cand_mask_img, (1, 1))

    # Flood fill exterior background seeds starting from all four image boundaries
    # Top and bottom edges
    for x in range(1, w + 1):
        if pad_mask.getpixel((x, 1)) == 255:
            ImageDraw.floodfill(pad_mask, (x, 1), 128)
        if pad_mask.getpixel((x, h)) == 255:
            ImageDraw.floodfill(pad_mask, (x, h), 128)

    # Left and right edges
    for y in range(1, h + 1):
        if pad_mask.getpixel((1, y)) == 255:
            ImageDraw.floodfill(pad_mask, (1, y), 128)
        if pad_mask.getpixel((w, y)) == 255:
            ImageDraw.floodfill(pad_mask, (w, y), 128)

    # Extract exterior background mask (128 = exterior background)
    pad_arr = np.array(pad_mask)
    ext_bg = pad_arr[1 : h + 1, 1 : w + 1] == 128

    # 4. Binary foreground mask: 255 = keep (character), 0 = discard (background)
    fg_mask_arr = (~ext_bg * 255).astype(np.uint8)
    fg_mask = Image.fromarray(fg_mask_arr, mode="L")

    # 5. Alpha feathering along silhouette boundary for smooth anti-aliased edges
    if feather_radius > 0:
        feathered_mask = fg_mask.filter(ImageFilter.GaussianBlur(radius=feather_radius))
    else:
        feathered_mask = fg_mask

    # If the original image already had transparency, intersect with original alpha
    if "A" in img.getbands():
        orig_alpha = img.split()[-1]
        final_alpha = Image.composite(feathered_mask, Image.new("L", (w, h), 0), orig_alpha)
    else:
        final_alpha = feathered_mask

    # 6. Edge defringing (color de-contamination)
    if defringe:
        alpha_arr = np.array(final_alpha, dtype=np.float32) / 255.0
        alpha_3d = np.expand_dims(alpha_arr, axis=2)

        # For transition zone pixels where 0.05 < alpha < 0.95, unmix background
        safe_alpha = np.maximum(alpha_3d, 0.25)
        de_fringed = (arr - (1.0 - alpha_3d) * bg_color) / safe_alpha
        de_fringed = np.clip(de_fringed, 0.0, 255.0)

        # Apply defringed colors to transition band
        transition_mask = (alpha_3d > 0.02) & (alpha_3d < 0.98)
        final_rgb = np.where(transition_mask, de_fringed, arr).astype(np.uint8)

        result_img = Image.fromarray(final_rgb, mode="RGB").convert("RGBA")
        result_img.putalpha(final_alpha)
        return result_img

    result_img = rgb_img.convert("RGBA")
    result_img.putalpha(final_alpha)
    return result_img


def process_character_image_file(
    source_path: Path | str,
    output_path: Path | str,
    color_tolerance: float = 35.0,
    feather_radius: float = 0.9,
    defringe: bool = True,
) -> Path:
    """Non-destructively process an image file and write transparent PNG to output_path.

    CRITICAL: The source_path file is opened read-only and NEVER modified or overwritten.
    """
    src = Path(source_path)
    dst = Path(output_path)

    if not src.is_file():
        raise FileNotFoundError(f"Source character image not found: {src}")

    dst.parent.mkdir(parents=True, exist_ok=True)

    with Image.open(src) as img:
        processed = remove_background(
            img,
            color_tolerance=color_tolerance,
            feather_radius=feather_radius,
            defringe=defringe,
        )
        # Save as PNG with RGBA transparency
        processed.save(dst, format="PNG", optimize=True)

    logger.info(
        "Successfully processed character background: %s -> %s (size: %d bytes)",
        src.name,
        dst.name,
        dst.stat().st_size,
    )
    return dst
