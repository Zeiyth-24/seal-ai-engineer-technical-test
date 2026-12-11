import re

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from app.parser import ParsedPage

HEADERS_TO_SPLIT_ON = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
]

_TABLE_LINE_PATTERN = re.compile(r"^\s*\|.*\|\s*$")


def _split_preserving_tables(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Pisahkan teks tanpa memotong blok tabel Markdown di tengah baris."""
    lines = text.splitlines()
    blocks: list[tuple[bool, str]] = []
    current_lines: list[str] = []
    in_table = False

    for line in lines:
        is_table_line = bool(_TABLE_LINE_PATTERN.match(line))
        if is_table_line != in_table and current_lines:
            blocks.append((in_table, "\n".join(current_lines).strip()))
            current_lines = []
        in_table = is_table_line
        current_lines.append(line)

    if current_lines:
        blocks.append((in_table, "\n".join(current_lines).strip()))

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[str] = []
    buffer = ""

    for is_table_block, block_text in blocks:
        if not block_text:
            continue

        if is_table_block:
            # Pertahankan tabel utuh bersama judul/pengantar singkat sebelumnya jika muat
            combined = f"{buffer}\n\n{block_text}".strip() if buffer else block_text
            if len(combined) <= chunk_size * 2:
                chunks.append(combined)
                buffer = ""
            else:
                if buffer:
                    chunks.extend(text_splitter.split_text(buffer))
                    buffer = ""
                chunks.append(block_text)
        else:
            candidate = f"{buffer}\n\n{block_text}".strip() if buffer else block_text
            if len(candidate) <= chunk_size:
                buffer = candidate
            else:
                if buffer:
                    chunks.extend(text_splitter.split_text(buffer))
                if len(block_text) > chunk_size:
                    chunks.extend(text_splitter.split_text(block_text))
                    buffer = ""
                else:
                    buffer = block_text

    if buffer:
        chunks.extend(text_splitter.split_text(buffer))

    return [chunk for chunk in chunks if chunk.strip()]


def chunk_parsed_pages(
    filename: str,
    parsed_pages: list[ParsedPage],
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Ubah halaman Markdown hasil parsing menjadi Document chunks dengan metadata halaman dan bagian."""
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS_TO_SPLIT_ON,
        strip_headers=False,
    )

    documents: list[Document] = []

    for parsed_page in parsed_pages:
        page_markdown = parsed_page.markdown.strip()
        if not page_markdown:
            continue

        header_docs = header_splitter.split_text(page_markdown)
        chunk_index = 0

        for header_doc in header_docs:
            section_parts = [
                header_doc.metadata[key]
                for key in ("h1", "h2", "h3")
                if key in header_doc.metadata and header_doc.metadata[key]
            ]
            section_label = " > ".join(section_parts) if section_parts else f"Halaman {parsed_page.page_number}"

            sub_chunks = _split_preserving_tables(
                header_doc.page_content,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

            for sub_chunk in sub_chunks:
                contextualized_text = (
                    f"[Dokumen: {filename} | Halaman: {parsed_page.page_number} | Bagian: {section_label}]\n"
                    f"{sub_chunk}"
                )
                documents.append(
                    Document(
                        page_content=contextualized_text,
                        metadata={
                            "source": filename,
                            "page": parsed_page.page_number,
                            "section": section_label,
                            "chunk_index": chunk_index,
                        },
                    )
                )
                chunk_index += 1

    return documents
