# Part B — Layout-Aware Text Extraction (Computer Vision)

Pipeline Python end-to-end untuk mengekstrak teks, posisi (bounding box), dan style visual (warna teks, ukuran font, ketebalan, alignment) dari gambar slide presentasi, menghapus teks asli dari background menggunakan **inpainting**, lalu merendernya kembali menjadi halaman **HTML interaktif yang dapat diedit**.

## Arsitektur Pipeline

```mermaid
flowchart LR
    Img["Slide Image (JPG/PNG)"] --> Resize["Normalize Canvas (1920px wide)"]
    Resize --> OCR["RapidOCR (Text + Polygon BBox)"]
    OCR --> Style["Style Analyzer (Lab Color, Cap-Height Font Size, Stroke Boldness, Stroke Mask)"]
    Style --> Group["Layout Grouper (Paragraph Blocks + Text Alignment + Line Height)"]
    Style --> Inpaint["OpenCV Telea Inpainting (Clean Background Layer)"]
    Group --> HTML["Jinja2 HTML Renderer (Editable Text Overlays + Floating Toolbar)"]
    Inpaint --> HTML
```

### Fitur Utama & Nilai Tambah
1. **Akurasi Teks & Posisi:** Menggunakan `RapidOCR` (PaddleOCR ONNX) untuk deteksi poligon ketat, lalu dikelompokkan menjadi blok paragraf yang koheren (`src/layout_grouper.py`) dengan stage koordinat tetap yang di-scale responsif agar posisi teks tidak bergeser di berbagai ukuran layar.
2. **Akurasi Style (`src/style_analyzer.py`):**
   - Estimasi warna background dari ring piksel tepi luar bounding box.
   - Segmentasi stroke huruf di ruang warna **CIE Lab** (akurat pada background solid, kartu gelap, maupun gradien) untuk mengambil warna teks inti tanpa bias anti-aliasing.
   - Estimasi `font-size` dari tinggi tinta vertikal aktual (ink cap-height) dan `font-weight` (regular vs bold) dari distance transform ketebalan stroke.
3. **Penanganan Teks Ganda (Nilai Tambah):** Menggunakan stroke-level mask + dilasi ringan + `cv2.inpaint(..., INPAINT_TELEA)` (`src/inpainter.py`) untuk menghapus teks asli dari background secara bersih sebelum overlay HTML diletakkan di atasnya.
4. **Fungsionalitas Edit Teks & Formatting Toolbar (Nilai Tambah):**
   - Setiap blok teks memakai `contenteditable="true"` sehingga langsung bisa diklik dan diubah tanpa merusak background.
   - Dilengkapi **floating formatting toolbar** (pilih font, ukuran `-/+`, **B**, *I*, U, warna teks, alignment kiri/tengah/kanan).
   - Dilengkapi tombol **Bandingkan Asli** (overlay gambar asli untuk validasi posisi), **Tampilkan BBox**, **Reset Teks**, dan **Unduh HTML**.

## Instalasi & Penggunaan

```bash
cd part-b-layout-extraction
uv sync --python 3.12

# Konversi seluruh folder slide sampel sekaligus
uv run python -m src.pipeline \
  --input "../../Sampel Slide Presentasi" \
  --output "output"
```

Setelah selesai, buka `output/index.html` atau file `.html` masing-masing slide di browser.
