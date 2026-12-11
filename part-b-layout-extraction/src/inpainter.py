"""Penghapusan teks asli dari gambar background menggunakan inpainting berbasis mask stroke."""

import cv2
import numpy as np

from src.models import BoundingBox


def build_text_inpaint_mask(
    image_shape: tuple[int, int],
    line_masks: list[tuple[BoundingBox, np.ndarray]],
    dilation_px: int = 5,
) -> np.ndarray:
    """Gabungkan mask stroke semua baris teks yang diekstrak menjadi satu binary mask full-image."""
    img_h, img_w = image_shape
    full_mask = np.zeros((img_h, img_w), dtype=np.uint8)

    for bbox, stroke_mask in line_masks:
        x1 = max(0, int(np.floor(bbox.x)))
        y1 = max(0, int(np.floor(bbox.y)))
        x2 = min(img_w, int(np.ceil(bbox.x2)))
        y2 = min(img_h, int(np.ceil(bbox.y2)))

        target_h = y2 - y1
        target_w = x2 - x1
        if target_h <= 0 or target_w <= 0:
            continue

        resized_mask = (
            stroke_mask
            if stroke_mask.shape == (target_h, target_w)
            else cv2.resize(stroke_mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        )
        full_mask[y1:y2, x1:x2] = np.maximum(full_mask[y1:y2, x1:x2], resized_mask)

    if dilation_px > 0:
        kernel_size = dilation_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        full_mask = cv2.dilate(full_mask, kernel, iterations=1)

    return full_mask


def inpaint_background(image_bgr: np.ndarray, text_mask: np.ndarray, radius: int = 5) -> np.ndarray:
    """Hapus teks asli dari background dengan OpenCV Telea inpainting."""
    if not np.any(text_mask):
        return image_bgr.copy()
    return cv2.inpaint(image_bgr, text_mask, inpaintRadius=radius, flags=cv2.INPAINT_TELEA)
