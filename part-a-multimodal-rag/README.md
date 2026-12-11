# Part A — Multimodal Retrieval Augmented Generation (RAG)

Pipeline Multimodal RAG end-to-end untuk mengonversi **Laporan Keuangan Bank Mandiri 2025 (PDF)** yang mengandung teks 2 kolom, tabel finansial, donut chart, dan infografis menjadi knowledge base vektor yang dapat ditanyai lewat REST API.

## Arsitektur Pipeline

```mermaid
flowchart LR
    PDF["PDF Upload (/ingest)"] --> Render["PyMuPDF Render (200 DPI PNG + Raw Text Hint)"]
    Render --> VLM["Gemini 3.5 Flash Multimodal Parser"]
    VLM --> Chunker["Table-Preserving Markdown Chunker + Page Metadata"]
    Chunker --> Embed["Gemini Embedding (gemini-embedding-001)"]
    Embed --> Chroma[("ChromaDB Persistent Store")]

    Q["User Question (/query)"] --> LG_R["LangGraph Node: retrieve"]
    Chroma --> LG_R
    LG_R --> LG_G["LangGraph Node: generate (Gemini 3.5 Flash)"]
    LG_G --> Resp["JSON Response (answer + pages + sources)"]
```

### Keputusan Desain Utama
- **Multimodal Page Parsing (`app/parser.py`)**: Raw text extraction dari PDF merusak urutan baca 2 kolom, menghilangkan pemetaan warna legend pada donut chart (mis. Komposisi DPK Halaman 6), dan mengacak urutan panah infografis (Halaman 8 & 9). Dengan merender setiap halaman menjadi gambar 200 DPI lalu mem-parsing-nya memakai **Gemini 3.5 Flash** (dibantu teks mentah sebagai referensi ejaan/angka), seluruh tabel, grafik, dan infografis terekstrak menjadi Markdown terstruktur.
- **Table-Preserving Chunking (`app/chunker.py`)**: Memecah berdasarkan heading Markdown (`#`, `##`, `###`) sambil menjaga agar blok tabel tidak terpotong di tengah baris, dan menyematkan metadata `source`, `page`, dan `section` pada setiap chunk.
- **LangGraph Orchestration (`app/rag_graph.py`)**: Alur `START -> retrieve -> generate -> END` yang deterministik (`temperature=0.0`) dan wajib mengembalikan daftar `pages` serta `sources` (snippet + skor relevansi) untuk memudahkan debugging hasil retrieval.

## Instalasi & Menjalankan Server

```bash
cd part-a-multimodal-rag
cp .env.example .env
# Isi GEMINI_API_KEY di dalam file .env

uv sync --python 3.12
uv run uvicorn app.main:app --reload --port 8000
```

Dokumentasi interaktif Swagger UI tersedia di `http://127.0.0.1:8000/docs`.

## Endpoint API

| Method | Endpoint | Deskripsi |
| --- | --- | --- |
| `GET` | `/health` | Cek status service dan daftar dokumen terindeks |
| `POST` | `/ingest` | Upload file PDF (`multipart/form-data`), jalankan multimodal parsing, chunking, embedding, dan simpan ke ChromaDB |
| `POST` | `/query` | Kirim pertanyaan JSON (`{question, top_k?, filename?}`), kembalikan jawaban ter-sintesis beserta `pages` & `sources` |
| `GET` | `/documents` | Daftar dokumen yang sudah terindeks beserta jumlah chunk & halaman |
| `DELETE` | `/documents/{filename}` | Hapus index untuk dokumen tertentu |

### Contoh Penggunaan (`curl`)

**1. Ingest PDF:**
```bash
curl -X POST "http://127.0.0.1:8000/ingest" \
  -F "file=@../../Laporan Keuangan Bank Mandiri 2025.pdf"
```

**2. Query Pertanyaan:**
```bash
curl -X POST "http://127.0.0.1:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Sebutkan presentase komposisi dana pihak ketiga (DPK) di Bank Mandiri pada tahun 2024 dan 2025?",
    "top_k": 6
  }'
```

## Evaluasi 6 Pertanyaan Wajib

Jalankan script evaluasi otomatis untuk menguji seluruh 6 pertanyaan kriteria evaluasi (teks, aturan penagihan, tabel sektor ekonomi, chart DPK, infografis alur pengaduan, dan daftar saluran pengaduan):

```bash
uv run python scripts/evaluate.py --pdf "../../Laporan Keuangan Bank Mandiri 2025.pdf"
```

## Unit Testing

```bash
uv run pytest
```
