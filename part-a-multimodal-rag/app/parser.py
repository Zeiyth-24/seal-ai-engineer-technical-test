import asyncio
import logging
import re
from dataclasses import dataclass

import pymupdf
from google import genai
from google.genai import errors, types

from app.config import Settings

logger = logging.getLogger(__name__)

PAGES_PER_BATCH = 3
MAX_RETRIES = 4

BATCH_PARSING_PROMPT = """\
Kamu adalah parser dokumen multimodal presisi tinggi untuk sistem RAG keuangan dan korporat.
Kamu akan menerima satu atau beberapa gambar halaman PDF secara berurutan beserta nomor halamannya.
Tugasmu adalah mengekstrak SELURUH informasi dari SETIAP halaman ke dalam Markdown terstruktur dalam bahasa asli dokumen (Bahasa Indonesia).

Format output WAJIB:
Awali setiap halaman persis dengan penanda berikut pada baris tersendiri:
<<<PAGE {nomor_halaman}>>>

Aturan ketat untuk setiap halaman:
1. TEKS & STRUKTUR:
   - Pertahankan urutan baca yang benar (termasuk layout 2 kolom: baca kolom kiri dari atas ke bawah, lalu kolom kanan).
   - Gunakan heading Markdown (`##`, `###`) untuk setiap judul/subjudul bagian.
   - Pertahankan daftar bernomor (`1.`, `2.`, ...) dan bullet point secara utuh dan lengkap, jangan meringkas atau menghilangkan poin.
2. TABEL:
   - Konversi setiap tabel menjadi tabel Markdown lengkap dengan header kolom, satuan (mis. `Dalam Rp juta`), dan seluruh angka persis seperti di dokumen.
   - Jangan gabungkan atau hilangkan baris/kolom.
3. GRAFIK / CHART (Donut Chart, Bar Chart, Line Chart, dll.):
   - Tuliskan judul grafik.
   - Petakan SETIAP warna/irisan pada grafik ke label legenda yang tepat, lalu sajikan datanya dalam bentuk tabel Markdown atau daftar yang eksplisit per tahun dan kategori (contoh: `Tahun 2024 - Giro dan Giro Wadiah: 39,31%`).
   - Pastikan tidak ada angka persentase yang tertukar antar kategori.
4. INFOGRAFIS / DIAGRAM ALUR / GAMBAR BERISI TEKS:
   - Jika berupa alur proses/flowchart, jelaskan langkah demi langkah sesuai arah panah secara berurutan (Langkah 1 -> Langkah 2 -> dst.) beserta media/sistem yang terlibat.
   - Jika berupa daftar kartu/ikon (mis. daftar saluran pengaduan), tuliskan setiap item lengkap dengan nama saluran dan detail kontaknya (nomor telepon, akun media sosial, email, website, dll.).
5. AKURASI:
   - Gunakan teks mentah referensi hanya untuk memastikan ejaan istilah dan angka tepat, tetapi SELALU prioritaskan visual gambar untuk struktur tabel, pemetaan warna chart, arah panah infografis, dan urutan baca.
   - Abaikan footer/header cetak yang hanya berisi nomor halaman cetak atau label sisi margin.
   - Outputkan HANYA penanda `<<<PAGE N>>>` dan konten Markdown bersih tanpa pembuka/penutup percakapan.
"""

_PAGE_MARKER_PATTERN = re.compile(r"<<<PAGE\s+(\d+)>>>")


@dataclass(frozen=True)
class ParsedPage:
    page_number: int
    markdown: str


def _render_pdf_pages(pdf_bytes: bytes, dpi: int) -> list[tuple[int, bytes, str]]:
    """Render setiap halaman PDF menjadi PNG bytes dan ambil teks mentah sebagai referensi."""
    pages: list[tuple[int, bytes, str]] = []
    zoom = dpi / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        for index, page in enumerate(document):
            pixmap = page.get_pixmap(matrix=matrix, alpha=False)
            png_bytes = pixmap.tobytes("png")
            raw_text = page.get_text("text").strip()
            pages.append((index + 1, png_bytes, raw_text))

    return pages


def _extract_retry_delay(error_text: str, attempt: int) -> float:
    match = re.search(r"retryDelay['\"]?\s*:\s*['\"]?(\d+)", error_text)
    if match:
        return min(65.0, float(match.group(1)) + 2.0)
    return min(60.0, 10.0 * (2**attempt))


def _split_batch_output(
    response_text: str,
    batch_pages: list[tuple[int, bytes, str]],
) -> list[ParsedPage]:
    matches = list(_PAGE_MARKER_PATTERN.finditer(response_text))
    extracted_by_page: dict[int, str] = {}

    for idx, match in enumerate(matches):
        page_num = int(match.group(1))
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(response_text)
        extracted_by_page[page_num] = response_text[start:end].strip()

    parsed: list[ParsedPage] = []
    for page_number, _png, raw_text in batch_pages:
        markdown = extracted_by_page.get(page_number, "").strip()
        if not markdown:
            if len(batch_pages) == 1 and response_text.strip():
                markdown = response_text.strip()
            else:
                logger.warning("Penanda halaman %d tidak ditemukan, fallback ke teks mentah.", page_number)
                markdown = raw_text
        parsed.append(ParsedPage(page_number=page_number, markdown=markdown))

    return parsed


async def _parse_page_batch(
    client: genai.Client,
    model_name: str,
    batch_pages: list[tuple[int, bytes, str]],
) -> list[ParsedPage]:
    contents: list[object] = [BATCH_PARSING_PROMPT]
    for page_number, png_bytes, raw_text in batch_pages:
        contents.append(f"\n--- GAMBAR HALAMAN {page_number} ---")
        contents.append(types.Part.from_bytes(data=png_bytes, mime_type="image/png"))
        if raw_text:
            contents.append(f"Teks mentah referensi halaman {page_number}:\n```text\n{raw_text}\n```")

    def _call_gemini() -> str:
        response = client.models.generate_content(
            model=model_name,
            contents=contents,
            config=types.GenerateContentConfig(temperature=0.0),
        )
        return (response.text or "").strip()

    response_text = ""
    for attempt in range(MAX_RETRIES):
        try:
            response_text = await asyncio.to_thread(_call_gemini)
            break
        except errors.ClientError as exc:
            if exc.code == 429 and attempt + 1 < MAX_RETRIES:
                delay = _extract_retry_delay(str(exc), attempt)
                logger.warning(
                    "Rate limit (429) saat parsing batch halaman %s, menunggu %.1fs...",
                    [p[0] for p in batch_pages],
                    delay,
                )
                await asyncio.sleep(delay)
            else:
                raise

    parsed = _split_batch_output(response_text, batch_pages)
    for item in parsed:
        logger.info("Selesai parsing multimodal halaman %d (%d karakter).", item.page_number, len(item.markdown))
    return parsed


async def parse_pdf_multimodal(pdf_bytes: bytes, settings: Settings) -> list[ParsedPage]:
    """Konversi PDF menjadi daftar halaman Markdown dengan batching efisien (hemat kuota RPM)."""
    if not settings.gemini_api_key:
        raise ValueError("GEMINI_API_KEY belum diset. Isi GEMINI_API_KEY di file .env.")

    rendered_pages = await asyncio.to_thread(_render_pdf_pages, pdf_bytes, settings.pdf_render_dpi)
    if not rendered_pages:
        raise ValueError("File PDF tidak memiliki halaman yang dapat dibaca.")

    client = genai.Client(api_key=settings.gemini_api_key)
    batches = [
        rendered_pages[i : i + PAGES_PER_BATCH]
        for i in range(0, len(rendered_pages), PAGES_PER_BATCH)
    ]

    all_parsed: list[ParsedPage] = []
    for batch in batches:
        batch_parsed = await _parse_page_batch(
            client=client,
            model_name=settings.gemini_vision_model,
            batch_pages=batch,
        )
        all_parsed.extend(batch_parsed)

    return sorted(all_parsed, key=lambda item: item.page_number)
