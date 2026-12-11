# AI Engineer Intern Technical Test — SEAL Batch 1 (2027)

Repositori ini berisi implementasi end-to-end untuk dua tugas teknis AI Engineer:

1. **[Part A — Multimodal Retrieval Augmented Generation (RAG)](./part-a-multimodal-rag)**
   REST API berbasis **FastAPI + LangGraph + ChromaDB + Gemini** yang mampu mem-parsing dokumen PDF keuangan kompleks (teks multi-kolom, tabel, donut chart, dan infografis) serta menjawab pertanyaan dengan rujukan halaman sumber.
2. **[Part B — Layout-Aware Text Extraction (Computer Vision)](./part-b-layout-extraction)**
   Pipeline Python berbasis **RapidOCR + OpenCV + Jinja2** yang memisahkan teks dari background slide presentasi, mengekstrak posisi (bounding box) dan style (warna, ukuran font, ketebalan, alignment), membersihkan teks asli dengan **inpainting**, lalu merendernya menjadi halaman **HTML interaktif yang dapat diedit** lengkap dengan floating formatting toolbar.

## Struktur Repositori

```text
ai-engineer-technical-test/
├── README.md
├── .gitignore
├── part-a-multimodal-rag/
│   ├── app/
│   │   ├── config.py
│   │   ├── schemas.py
│   │   ├── parser.py        # PyMuPDF render + Gemini 2.5 Flash multimodal parser
│   │   ├── chunker.py       # Markdown header + table-preserving chunker
│   │   ├── vectorstore.py   # Persistent ChromaDB + Gemini embeddings
│   │   ├── rag_graph.py     # LangGraph StateGraph (retrieve -> generate)
│   │   └── main.py          # FastAPI endpoints (/ingest, /query, /documents, /health)
│   ├── scripts/
│   │   └── evaluate.py      # Evaluasi otomatis 6 pertanyaan wajib
│   ├── tests/
│   │   └── test_pipeline.py
│   ├── pyproject.toml
│   ├── .env.example
│   └── README.md
└── part-b-layout-extraction/
    ├── src/
    │   ├── models.py
    │   ├── style_analyzer.py # Ekstraksi warna (Lab), font size (cap-height), bold, stroke mask
    │   ├── layout_grouper.py # Pengelompokan baris menjadi paragraf + alignment
    │   ├── inpainter.py      # Penghapusan teks asli via OpenCV Telea inpainting
    │   ├── html_renderer.py  # Generator HTML editable + floating toolbar + galeri index
    │   └── pipeline.py       # CLI end-to-end
    ├── output/               # Hasil HTML per slide + index.html
    ├── pyproject.toml
    └── README.md
```

## Prasyarat

- Python `3.12`
- [`uv`](https://docs.astral.sh/uv/) (direkomendasikan) atau `pip`
- `GEMINI_API_KEY` (khusus untuk Part A — dapatkan gratis di [Google AI Studio](https://aistudio.google.com/apikey))

## Quick Start

Lihat panduan detail di masing-masing folder:
- [Panduan Part A — Multimodal RAG](./part-a-multimodal-rag/README.md)
- [Panduan Part B — Layout-Aware Text Extraction](./part-b-layout-extraction/README.md)
