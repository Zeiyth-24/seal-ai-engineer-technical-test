"""Pengelompokan baris OCR menjadi blok paragraf yang utuh beserta estimasi alignment."""

import numpy as np

from src.models import BoundingBox, TextBlock, TextLine


def _hex_to_rgb(hex_color: str) -> np.ndarray:
    clean = hex_color.lstrip("#")
    return np.array([int(clean[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float32)


def _colors_compatible(hex_a: str, hex_b: str, max_distance: float = 65.0) -> bool:
    return float(np.linalg.norm(_hex_to_rgb(hex_a) - _hex_to_rgb(hex_b))) <= max_distance


def is_brand_logo_region(line: TextLine, img_width: int, img_height: int) -> bool:
    """Deteksi area logo brand di pojok kanan atas agar tetap utuh pada background."""
    return line.bbox.x >= img_width * 0.80 and line.bbox.y <= img_height * 0.18


def _lines_belong_to_same_block(prev: TextLine, curr: TextLine) -> bool:
    avg_height = (prev.bbox.height + curr.bbox.height) / 2.0
    if avg_height <= 0:
        return False

    # Ukuran font harus seragam (toleransi 30%)
    size_ratio = max(prev.font_size_px, curr.font_size_px) / max(1.0, min(prev.font_size_px, curr.font_size_px))
    if size_ratio > 1.30:
        return False

    # Warna teks harus kompatibel
    if not _colors_compatible(prev.text_color_hex, curr.text_color_hex):
        return False

    # Jarak vertikal antar baris harus wajar (<= 0.95x tinggi baris)
    vertical_gap = curr.bbox.y - prev.bbox.y2
    if vertical_gap < -avg_height * 0.35 or vertical_gap > avg_height * 0.95:
        return False

    # Harus memiliki overlap horizontal atau sejajar kiri/tengah
    overlap_x = min(prev.bbox.x2, curr.bbox.x2) - max(prev.bbox.x, curr.bbox.x)
    min_width = max(1.0, min(prev.bbox.width, curr.bbox.width))
    left_diff = abs(prev.bbox.x - curr.bbox.x)
    center_diff = abs(prev.bbox.cx - curr.bbox.cx)

    if overlap_x < min_width * 0.25 and left_diff > avg_height * 1.2 and center_diff > avg_height * 1.5:
        return False

    return True


def _infer_text_align(lines: list[TextLine]) -> str:
    if len(lines) <= 1:
        return "left"

    lefts = np.array([line.bbox.x for line in lines])
    centers = np.array([line.bbox.cx for line in lines])
    rights = np.array([line.bbox.x2 for line in lines])

    left_std = float(np.std(lefts))
    center_std = float(np.std(centers))
    right_std = float(np.std(rights))

    min_std = min(left_std, center_std, right_std)
    if min_std == center_std and center_std < left_std * 0.85:
        return "center"
    if min_std == right_std and right_std < left_std * 0.75:
        return "right"
    return "left"


def group_lines_into_blocks(
    lines: list[TextLine],
    img_width: int,
    img_height: int,
    skip_brand_logo: bool = True,
) -> list[TextBlock]:
    """Kelompokkan daftar TextLine menjadi daftar TextBlock terurut dari atas ke bawah."""
    filtered = [
        line
        for line in lines
        if line.text.strip() and not (skip_brand_logo and is_brand_logo_region(line, img_width, img_height))
    ]

    # Urutkan sementara berdasarkan y atas lalu x kiri
    sorted_lines = sorted(filtered, key=lambda item: (item.bbox.y, item.bbox.x))

    groups: list[list[TextLine]] = []
    for line in sorted_lines:
        matched_group: list[TextLine] | None = None
        best_gap = float("inf")

        for group in groups:
            last_line = group[-1]
            if _lines_belong_to_same_block(last_line, line):
                gap = abs(line.bbox.y - last_line.bbox.y2)
                if gap < best_gap:
                    best_gap = gap
                    matched_group = group

        if matched_group is not None:
            matched_group.append(line)
        else:
            groups.append([line])

    blocks: list[TextBlock] = []
    for index, group in enumerate(groups, start=1):
        ordered = sorted(group, key=lambda item: item.bbox.y)
        x1 = min(line.bbox.x for line in ordered)
        y1 = min(line.bbox.y for line in ordered)
        x2 = max(line.bbox.x2 for line in ordered)
        y2 = max(line.bbox.y2 for line in ordered)

        font_size_px = round(float(np.median([line.font_size_px for line in ordered])), 1)
        bold_votes = sum(1 for line in ordered if line.font_weight >= 700)
        font_weight = 700 if bold_votes >= (len(ordered) / 2.0) else 400

        # Estimasi line-height aktual dari jarak antar baseline baris
        if len(ordered) >= 2:
            vertical_steps = [
                ordered[i + 1].bbox.cy - ordered[i].bbox.cy
                for i in range(len(ordered) - 1)
                if ordered[i + 1].bbox.cy > ordered[i].bbox.cy
            ]
            avg_step = float(np.median(vertical_steps)) if vertical_steps else font_size_px * 1.25
            line_height = round(float(np.clip(avg_step / max(1.0, font_size_px), 1.05, 1.65)), 2)
        else:
            line_height = 1.18

        text_align = _infer_text_align(ordered)
        # Pilih warna teks dari baris terpanjang agar paling representatif
        longest_line = max(ordered, key=lambda item: len(item.text))

        blocks.append(
            TextBlock(
                block_id=f"text-block-{index}",
                lines=tuple(ordered),
                bbox=BoundingBox(x=x1, y=y1, width=x2 - x1, height=y2 - y1),
                text_color_hex=longest_line.text_color_hex,
                bg_color_hex=longest_line.bg_color_hex,
                font_size_px=font_size_px,
                font_weight=font_weight,
                text_align=text_align,
                line_height=line_height,
            )
        )

    return blocks
