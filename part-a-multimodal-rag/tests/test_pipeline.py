from fastapi.testclient import TestClient

from app.chunker import chunk_parsed_pages
from app.main import app
from app.parser import ParsedPage


def test_chunker_preserves_markdown_table_and_page_metadata() -> None:
    sample_md = """\
## KREDIT YANG DIBERIKAN BERDASARKAN SEKTOR EKONOMI

| Sektor Ekonomi | 2024 | 2025 | Nominal | % |
| --- | --- | --- | --- | --- |
| Tambang | 145.571.176 | 157.186.029 | 11.614.853 | 7,98 |
| Konstruksi | 99.883.788 | 108.148.636 | 8.264.848 | 8,27 |
"""
    chunks = chunk_parsed_pages(
        filename="Laporan Keuangan Bank Mandiri 2025.pdf",
        parsed_pages=[ParsedPage(page_number=4, markdown=sample_md)],
        chunk_size=1200,
        chunk_overlap=200,
    )

    assert len(chunks) == 1
    assert chunks[0].metadata["page"] == 4
    assert chunks[0].metadata["source"] == "Laporan Keuangan Bank Mandiri 2025.pdf"
    assert "Tambang" in chunks[0].page_content
    assert "Konstruksi" in chunks[0].page_content
    assert "11.614.853" in chunks[0].page_content


def test_health_endpoint_responds() -> None:
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert "status" in body
    assert "collection" in body


def test_ingest_rejects_non_pdf_file() -> None:
    client = TestClient(app)
    response = client.post(
        "/ingest",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert response.status_code == 400
    assert "PDF" in response.json()["detail"]
