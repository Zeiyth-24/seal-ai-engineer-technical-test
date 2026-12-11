"""Analisis warna teks, warna background, ukuran font, ketebalan, kontras, dan mask stroke."""

import cv2
import numpy as np

from src.models import BoundingBox


def _bgr_to_hex(bgr: np.ndarray) -> str:
    b, g, r = (int(np.clip(round(float(c)), 0, 255)) for c in bgr)
    return f"#{r:02x}{g:02x}{b:02x}"


def _sample_border_background(image_bgr: np.ndarray, bbox: BoundingBox, pad: int = 8) -> np.ndarray:
    """Estimasi warna background di sekitar bounding box menggunakan median piksel tepi luar."""
    img_h, img_w = image_bgr.shape[:2]
    x1 = max(0, int(np.floor(bbox.x)) - pad)
    y1 = max(0, int(np.floor(bbox.y)) - pad)
    x2 = min(img_w, int(np.ceil(bbox.x2)) + pad)
    y2 = min(img_h, int(np.ceil(bbox.y2)) + pad)

    inner_x1 = max(0, int(np.floor(bbox.x)))
    inner_y1 = max(0, int(np.floor(bbox.y)))
    inner_x2 = min(img_w, int(np.ceil(bbox.x2)))
    inner_y2 = min(img_h, int(np.ceil(bbox.y2)))

    ring_mask = np.ones((y2 - y1, x2 - x1), dtype=bool)
    ring_mask[
        inner_y1 - y1 : inner_y2 - y1,
        inner_x1 - x1 : inner_x2 - x1,
    ] = False

    patch = image_bgr[y1:y2, x1:x2]
    border_pixels = patch[ring_mask]
    if border_pixels.size == 0:
        return np.median(patch.reshape(-1, 3), axis=0)
    return np.median(border_pixels, axis=0)


def extract_line_style_and_mask(
    image_bgr: np.ndarray,
    bbox: BoundingBox,
) -> tuple[str, str, float, int, float, np.ndarray, np.ndarray]:
    """Ekstrak (text_hex, bg_hex, font_size_px, font_weight, lab_contrast, stroke_mask, ocr_gray)."""
    img_h, img_w = image_bgr.shape[:2]
    x1 = max(0, int(np.floor(bbox.x)))
    y1 = max(0, int(np.floor(bbox.y)))
    x2 = min(img_w, int(np.ceil(bbox.x2)))
    y2 = min(img_h, int(np.ceil(bbox.y2)))

    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        empty = np.zeros((1, 1), dtype=np.uint8)
        return "#111827", "#ffffff", max(14.0, bbox.height * 0.78), 400, 0.0, empty, np.full((1, 1), 255, dtype=np.uint8)

    bg_bgr = _sample_border_background(image_bgr, bbox, pad=8)

    # Hitung jarak warna tiap piksel terhadap background di ruang Lab
    crop_lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_patch = np.uint8([[np.clip(bg_bgr, 0, 255)]])
    bg_lab = cv2.cvtColor(bg_patch, cv2.COLOR_BGR2LAB).astype(np.float32)[0, 0]

    color_dist = np.linalg.norm(crop_lab - bg_lab, axis=2)
    max_dist = float(np.max(color_dist))
    if max_dist < 5.0:
        empty = np.zeros(crop.shape[:2], dtype=np.uint8)
        return "#111827", _bgr_to_hex(bg_bgr), max(14.0, bbox.height * 0.78), 400, max_dist, empty, np.full(
            crop.shape[:2], 255, dtype=np.uint8
        )

    norm_dist = np.clip((color_dist / max_dist) * 255.0, 0, 255).astype(np.uint8)
    otsu_thresh, _ = cv2.threshold(norm_dist, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    min_abs_thresh = max(12.0, float(otsu_thresh) / 255.0 * max_dist)
    stroke_mask = np.where(color_dist >= min_abs_thresh, 255, 0).astype(np.uint8)

    # Gambar grayscale hitam-di-atas-putih untuk refinement spasi OCR
    ocr_gray = 255 - norm_dist

    fg_pixels = crop[stroke_mask > 0]
    if fg_pixels.shape[0] >= 10:
        fg_dists = color_dist[stroke_mask > 0]
        core_cutoff = float(np.percentile(fg_dists, 60))
        core_pixels = fg_pixels[fg_dists >= core_cutoff]
        text_bgr = np.median(core_pixels if core_pixels.shape[0] > 0 else fg_pixels, axis=0)
    else:
        text_bgr = np.array([20.0, 20.0, 20.0])

    text_patch = np.uint8([[np.clip(text_bgr, 0, 255)]])
    text_lab = cv2.cvtColor(text_patch, cv2.COLOR_BGR2LAB).astype(np.float32)[0, 0]
    lab_contrast = float(np.linalg.norm(text_lab - bg_lab))

    # Estimasi ukuran font dari tinggi tinta vertikal aktual (ink height ~0.92-1.0x CSS font-size)
    row_counts = np.count_nonzero(stroke_mask, axis=1)
    active_rows = np.where(row_counts > max(1, int(crop.shape[1] * 0.005)))[0]
    if active_rows.size >= 3:
        ink_height = float(active_rows[-1] - active_rows[0] + 1)
    else:
        ink_height = float(crop.shape[0]) * 0.78

    font_size_px = round(max(12.0, min(bbox.height * 0.92, ink_height * 0.92)), 1)

    # Estimasi bold vs regular menggunakan distance transform pada stroke mask
    dist_transform = cv2.distanceTransform(stroke_mask, cv2.DIST_L2, 3)
    nonzero_dt = dist_transform[dist_transform > 0]
    if nonzero_dt.size > 0 and ink_height > 0:
        stroke_width_est = float(np.percentile(nonzero_dt, 80)) * 2.0
        stroke_ratio = stroke_width_est / ink_height
        font_weight = 700 if stroke_ratio >= 0.118 else 400
    else:
        font_weight = 400

    return _bgr_to_hex(text_bgr), _bgr_to_hex(bg_bgr), font_size_px, font_weight, lab_contrast, stroke_mask, ocr_gray
