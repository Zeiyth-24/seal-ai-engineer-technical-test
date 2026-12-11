"""Pipeline end-to-end: Gambar Slide -> OCR + Spacing Refinement + Style -> Inpainting -> Editable HTML."""

import argparse
import json
import logging
import re
import shutil
import subprocess
import unicodedata
from dataclasses import asdict
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from src.html_renderer import render_gallery_index, render_slide_html
from src.inpainter import build_text_inpaint_mask, inpaint_background
from src.layout_grouper import group_lines_into_blocks, is_brand_logo_region
from src.models import BoundingBox, TextBlock, TextLine
from src.style_analyzer import extract_line_style_and_mask

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
HAS_TESSERACT = shutil.which("tesseract") is not None


def _resize_to_target_width(image_bgr: np.ndarray, target_width: int) -> np.ndarray:
    img_h, img_w = image_bgr.shape[:2]
    if img_w <= target_width:
        return image_bgr
    scale = target_width / float(img_w)
    target_h = int(round(img_h * scale))
    return cv2.resize(image_bgr, (target_width, target_h), interpolation=cv2.INTER_AREA)


def _refine_spacing_with_tesseract(ocr_gray: np.ndarray, rapid_text: str) -> str:
    """Gunakan Tesseract PSM 7 pada crop bersih untuk memperbaiki spasi kata Latin yang hilang."""
    if not HAS_TESSERACT or ocr_gray.size == 0:
        return rapid_text

    # Upscale crop kecil dan beri padding putih agar Tesseract membaca akurat
    h, w = ocr_gray.shape[:2]
    if h < 48:
        scale = 48.0 / max(1, h)
        ocr_gray = cv2.resize(ocr_gray, (int(w * scale), 48), interpolation=cv2.INTER_CUBIC)
    padded = cv2.copyMakeBorder(ocr_gray, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)

    ok, png_buf = cv2.imencode(".png", padded)
    if not ok:
        return rapid_text

    try:
        proc = subprocess.run(
            ["tesseract", "stdin", "stdout", "--psm", "7", "-l", "eng"],
            input=png_buf.tobytes(),
            capture_output=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return rapid_text

    if proc.returncode != 0:
        return rapid_text

    tess_text = " ".join(proc.stdout.decode("utf-8", errors="ignore").strip().split())
    if not tess_text:
        return rapid_text

    if "|" not in rapid_text:
        tess_text = tess_text.strip("| ").strip()
    if rapid_text.isascii():
        tess_text = unicodedata.normalize("NFKD", tess_text).encode("ascii", "ignore").decode("ascii")

    norm_rapid = re.sub(r"[^a-z0-9]", "", rapid_text.lower())
    norm_tess = re.sub(r"[^a-z0-9]", "", tess_text.lower())
    if not norm_rapid or not norm_tess:
        return rapid_text

    similarity = SequenceMatcher(None, norm_rapid, norm_tess).ratio()
    if similarity >= 0.82:
        return tess_text
    return rapid_text


def process_slide_image(
    image_path: Path,
    output_dir: Path,
    ocr_engine: RapidOCR,
    target_width: int = 1920,
    min_confidence: float = 0.55,
    min_lab_contrast: float = 30.0,
    skip_brand_logo: bool = True,
    save_debug_artifacts: bool = True,
) -> dict[str, object]:
    """Proses satu gambar slide menjadi file HTML editable + metadata JSON."""
    raw_bgr = cv2.imread(str(image_path))
    if raw_bgr is None:
        raise FileNotFoundError(f"Gagal membaca gambar: {image_path}")

    working_bgr = _resize_to_target_width(raw_bgr, target_width)
    img_h, img_w = working_bgr.shape[:2]

    ocr_result, _elapsed = ocr_engine(working_bgr)
    extracted_lines: list[TextLine] = []
    line_masks_by_id: dict[int, tuple[BoundingBox, np.ndarray]] = {}

    if ocr_result:
        for idx, item in enumerate(ocr_result):
            polygon_raw, text, score = item
            confidence = float(score)
            cleaned_text = str(text).strip()
            if not cleaned_text or confidence < min_confidence:
                continue

            xs = [float(pt[0]) for pt in polygon_raw]
            ys = [float(pt[1]) for pt in polygon_raw]
            bbox = BoundingBox(
                x=min(xs),
                y=min(ys),
                width=max(xs) - min(xs),
                height=max(ys) - min(ys),
            )
            if bbox.width < 4 or bbox.height < 6:
                continue

            (
                text_hex,
                bg_hex,
                font_size_px,
                font_weight,
                lab_contrast,
                stroke_mask,
                ocr_gray,
            ) = extract_line_style_and_mask(working_bgr, bbox)

            # Abaikan watermark/grafik dekoratif berkontras sangat rendah pada background
            if lab_contrast < min_lab_contrast:
                continue

            refined_text = _refine_spacing_with_tesseract(ocr_gray, cleaned_text)

            line = TextLine(
                text=refined_text,
                confidence=round(confidence, 4),
                bbox=bbox,
                polygon=tuple((float(pt[0]), float(pt[1])) for pt in polygon_raw),
                text_color_hex=text_hex,
                bg_color_hex=bg_hex,
                font_size_px=font_size_px,
                font_weight=font_weight,
            )

            if skip_brand_logo and is_brand_logo_region(line, img_w, img_h):
                continue

            extracted_lines.append(line)
            line_masks_by_id[idx] = (bbox, stroke_mask)

    blocks: list[TextBlock] = group_lines_into_blocks(
        extracted_lines,
        img_width=img_w,
        img_height=img_h,
        skip_brand_logo=skip_brand_logo,
    )

    inpaint_mask = build_text_inpaint_mask(
        image_shape=(img_h, img_w),
        line_masks=list(line_masks_by_id.values()),
        dilation_px=8,
    )
    inpainted_bgr = inpaint_background(working_bgr, inpaint_mask, radius=9)

    safe_stem = image_path.stem.replace(" ", "_")
    html_path = output_dir / f"{safe_stem}.html"
    render_slide_html(
        slide_title=image_path.stem,
        output_path=html_path,
        inpainted_bgr=inpainted_bgr,
        original_bgr=working_bgr,
        blocks=blocks,
    )

    if save_debug_artifacts:
        debug_dir = output_dir / "assets"
        debug_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_dir / f"{safe_stem}_inpainted.jpg"), inpainted_bgr)
        metadata_path = debug_dir / f"{safe_stem}_layout.json"
        metadata_payload = {
            "source_image": image_path.name,
            "canvas_width": img_w,
            "canvas_height": img_h,
            "blocks": [
                {
                    "block_id": block.block_id,
                    "text": block.text,
                    "bbox": asdict(block.bbox),
                    "text_color_hex": block.text_color_hex,
                    "bg_color_hex": block.bg_color_hex,
                    "font_size_px": block.font_size_px,
                    "font_weight": block.font_weight,
                    "text_align": block.text_align,
                    "line_height": block.line_height,
                }
                for block in blocks
            ],
        }
        metadata_path.write_text(json.dumps(metadata_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(
        "Selesai: %s -> %s (%d baris -> %d blok teks)",
        image_path.name,
        html_path.name,
        len(extracted_lines),
        len(blocks),
    )

    return {
        "title": image_path.stem,
        "filename": html_path.name,
        "blocks_count": len(blocks),
        "lines_count": len(extracted_lines),
        "width": img_w,
        "height": img_h,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Konversi gambar slide presentasi menjadi halaman HTML dengan overlay teks editable."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path ke satu file gambar slide atau direktori berisi gambar slide.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output"),
        help="Direktori output untuk file HTML hasil konversi.",
    )
    parser.add_argument("--width", type=int, default=1920, help="Lebar kanvas kerja (px).")
    parser.add_argument("--keep-logo", action="store_true", help="Ikut ekstrak teks logo di pojok kanan atas.")
    args = parser.parse_args()

    if args.input.is_dir():
        image_paths = sorted(
            path for path in args.input.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    elif args.input.is_file():
        image_paths = [args.input]
    else:
        raise FileNotFoundError(f"Path input tidak ditemukan: {args.input}")

    if not image_paths:
        raise ValueError(f"Tidak ada file gambar yang didukung di: {args.input}")

    ocr_engine = RapidOCR()
    slides_meta: list[dict[str, object]] = []

    for image_path in image_paths:
        meta = process_slide_image(
            image_path=image_path,
            output_dir=args.output,
            ocr_engine=ocr_engine,
            target_width=args.width,
            skip_brand_logo=not args.keep_logo,
        )
        slides_meta.append(meta)

    index_path = render_gallery_index(args.output, slides_meta)
    logger.info("Galeri HTML tersimpan di: %s", index_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
