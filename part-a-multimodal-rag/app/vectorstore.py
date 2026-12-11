import logging
from collections import defaultdict
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.config import Settings
from app.schemas import DocumentSummary

logger = logging.getLogger(__name__)


class VectorStoreService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        persist_dir: Path = settings.chroma_persist_dir
        persist_dir.mkdir(parents=True, exist_ok=True)

        self._embeddings = GoogleGenerativeAIEmbeddings(
            model=settings.gemini_embedding_model,
            google_api_key=settings.gemini_api_key,
        )
        self._store = Chroma(
            collection_name=settings.chroma_collection_name,
            embedding_function=self._embeddings,
            persist_directory=str(persist_dir),
        )

    def upsert_document(self, filename: str, documents: list[Document]) -> int:
        """Ganti seluruh chunk milik filename agar re-ingest bersifat idempoten."""
        self.delete_document(filename)
        if not documents:
            return 0

        ids = [
            f"{filename}::p{doc.metadata['page']}::c{doc.metadata['chunk_index']}"
            for doc in documents
        ]
        self._store.add_documents(documents=documents, ids=ids)
        logger.info("Menyimpan %d chunk untuk dokumen '%s' ke ChromaDB.", len(documents), filename)
        return len(documents)

    def search(
        self,
        query: str,
        top_k: int,
        filename: str | None = None,
    ) -> list[tuple[Document, float]]:
        search_filter = {"source": filename} if filename else None
        results = self._store.similarity_search_with_relevance_scores(
            query=query,
            k=top_k,
            filter=search_filter,
        )
        return results

    def list_documents(self) -> list[DocumentSummary]:
        collection_data = self._store.get(include=["metadatas"])
        metadatas = collection_data.get("metadatas") or []

        pages_by_file: dict[str, set[int]] = defaultdict(set)
        counts_by_file: dict[str, int] = defaultdict(int)

        for meta in metadatas:
            if not meta:
                continue
            source = str(meta.get("source", "unknown"))
            counts_by_file[source] += 1
            if "page" in meta:
                pages_by_file[source].add(int(meta["page"]))

        return [
            DocumentSummary(
                filename=source,
                chunks_count=counts_by_file[source],
                pages=sorted(pages_by_file[source]),
            )
            for source in sorted(counts_by_file)
        ]

    def total_chunks(self) -> int:
        collection_data = self._store.get(include=[])
        return len(collection_data.get("ids") or [])

    def delete_document(self, filename: str) -> int:
        existing = self._store.get(where={"source": filename}, include=[])
        existing_ids = existing.get("ids") or []
        if existing_ids:
            self._store.delete(ids=existing_ids)
            logger.info("Menghapus %d chunk lama untuk dokumen '%s'.", len(existing_ids), filename)
        return len(existing_ids)
