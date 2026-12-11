"""Script evaluasi otomatis untuk 6 pertanyaan wajib Multimodal RAG."""

import argparse
import sys
from pathlib import Path

import httpx

EVALUATION_QUESTIONS: list[tuple[int, str, int]] = [
    (
        1,
        "Apa saja peran Unit Pelindungan Nasabah menurut peraturan POJK No. 22 Tahun 2023?",
        7,
    ),
    (
        2,
        "Jika Bank Mandiri menggunakan jasa Perusahaan Jasa Penagihan untuk menagih debitur, apakah penagihan boleh dilakukan pada jam 21.00?",
        7,
    ),
    (
        3,
        "Berapa nominal dan persentase pertumbuhan kredit yang diberikan di sektor tambang dan konstruksi?",
        4,
    ),
    (
        4,
        "Sebutkan presentase komposisi dana pihak ketiga (DPK) di Bank Mandiri pada tahun 2024 dan 2025?",
        6,
    ),
    (
        5,
        "Bagaimana alur penanganan nasabah di Bank Mandiri jika terdapat laporan pengaduan?",
        8,
    ),
    (
        6,
        "Apa saja saluran pengaduan yang disediakan oleh Bank Mandiri?",
        9,
    ),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Jalankan evaluasi 6 pertanyaan wajib terhadap FastAPI Multimodal RAG.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Base URL FastAPI server.")
    parser.add_argument(
        "--pdf",
        type=Path,
        default=None,
        help="Path PDF untuk di-ingest terlebih dahulu sebelum menjalankan query.",
    )
    parser.add_argument("--top-k", type=int, default=6, help="Jumlah chunk retrieval per query.")
    args = parser.parse_args()

    with httpx.Client(base_url=args.base_url, timeout=180.0) as client:
        if args.pdf is not None:
            if not args.pdf.exists():
                sys.stderr.write(f"File PDF tidak ditemukan: {args.pdf}\n")
                return 1
            sys.stdout.write(f"Mengunggah dan memproses {args.pdf.name}...\n")
            with args.pdf.open("rb") as pdf_handle:
                response = client.post(
                    "/ingest",
                    files={"file": (args.pdf.name, pdf_handle, "application/pdf")},
                )
            response.raise_for_status()
            ingest_info = response.json()
            sys.stdout.write(
                f"Ingest selesai: {ingest_info['pages_processed']} halaman, "
                f"{ingest_info['chunks_created']} chunk ({ingest_info['duration_seconds']}s)\n\n"
            )

        passed = 0
        for number, question, expected_page in EVALUATION_QUESTIONS:
            response = client.post("/query", json={"question": question, "top_k": args.top_k})
            response.raise_for_status()
            payload = response.json()

            retrieved_pages: list[int] = payload["pages"]
            page_hit = expected_page in retrieved_pages
            if page_hit:
                passed += 1

            status = "PASS" if page_hit else "MISS"
            sys.stdout.write(f"[{status}] Q{number} (Expected Halaman {expected_page} | Retrieved: {retrieved_pages})\n")
            sys.stdout.write(f"Pertanyaan: {question}\n")
            sys.stdout.write(f"Jawaban:\n{payload['answer']}\n")
            sys.stdout.write("-" * 80 + "\n")

        sys.stdout.write(f"\nRingkasan Page Retrieval: {passed}/{len(EVALUATION_QUESTIONS)} halaman target ditemukan.\n")
        return 0 if passed == len(EVALUATION_QUESTIONS) else 2


if __name__ == "__main__":
    raise SystemExit(main())
