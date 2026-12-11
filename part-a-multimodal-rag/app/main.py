import asyncio
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.chunker import chunk_parsed_pages
from app.config import Settings, get_settings
from app.parser import parse_pdf_multimodal
from app.rag_graph import RAGPipeline
from app.schemas import DocumentSummary, HealthResponse, IngestResponse, QueryRequest, QueryResponse
from app.vectorstore import VectorStoreService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


class AppContainer:
    settings: Settings
    vectorstore: VectorStoreService | None = None
    rag_pipeline: RAGPipeline | None = None


container = AppContainer()


def _ensure_services() -> tuple[VectorStoreService, RAGPipeline]:
    settings = get_settings()
    if not settings.gemini_api_key:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY belum dikonfigurasi. Tambahkan GEMINI_API_KEY di file .env.",
        )
    if container.vectorstore is None:
        container.vectorstore = VectorStoreService(settings)
    if container.rag_pipeline is None:
        container.rag_pipeline = RAGPipeline(settings, container.vectorstore)
    return container.vectorstore, container.rag_pipeline


@asynccontextmanager
async def lifespan(_app: FastAPI):
    container.settings = get_settings()
    if container.settings.gemini_api_key:
        container.vectorstore = VectorStoreService(container.settings)
        container.rag_pipeline = RAGPipeline(container.settings, container.vectorstore)
        logger.info("VectorStore dan RAGPipeline siap digunakan.")
    else:
        logger.warning("GEMINI_API_KEY belum diset. Endpoint /ingest dan /query membutuhkan GEMINI_API_KEY.")
    yield


app = FastAPI(
    title="Multimodal RAG API — Bank Mandiri Report",
    description=(
        "End-to-end Multimodal RAG pipeline (FastAPI + LangGraph + ChromaDB + Gemini) "
        "untuk parsing PDF berisi teks, tabel, grafik, dan infografis."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    settings = get_settings()
    if container.vectorstore is None:
        return HealthResponse(
            status="degraded (GEMINI_API_KEY missing)",
            collection=settings.chroma_collection_name,
            total_chunks=0,
            indexed_documents=[],
        )
    docs = container.vectorstore.list_documents()
    return HealthResponse(
        status="ok",
        collection=settings.chroma_collection_name,
        total_chunks=container.vectorstore.total_chunks(),
        indexed_documents=[doc.filename for doc in docs],
    )


@app.post("/ingest", response_model=IngestResponse, tags=["RAG"])
async def ingest_pdf(file: UploadFile = File(...)) -> IngestResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="File harus berformat PDF (.pdf).")

    vectorstore, _ = _ensure_services()
    settings = get_settings()

    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="File PDF kosong.")

    start_time = time.perf_counter()
    try:
        parsed_pages = await parse_pdf_multimodal(pdf_bytes, settings)
        chunks = chunk_parsed_pages(
            filename=file.filename,
            parsed_pages=parsed_pages,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        chunks_created = await asyncio.to_thread(vectorstore.upsert_document, file.filename, chunks)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Gagal memproses file PDF '%s'.", file.filename)
        raise HTTPException(status_code=500, detail=f"Gagal memproses PDF: {exc}") from exc

    duration = round(time.perf_counter() - start_time, 2)
    return IngestResponse(
        filename=file.filename,
        pages_processed=len(parsed_pages),
        chunks_created=chunks_created,
        duration_seconds=duration,
        message=f"Berhasil mengindeks {len(parsed_pages)} halaman menjadi {chunks_created} chunk.",
    )


@app.post("/query", response_model=QueryResponse, tags=["RAG"])
async def query_documents(request: QueryRequest) -> QueryResponse:
    _, rag_pipeline = _ensure_services()
    try:
        return await asyncio.to_thread(
            rag_pipeline.invoke,
            request.question,
            request.top_k,
            request.filename,
        )
    except Exception as exc:
        logger.exception("Gagal menjawab pertanyaan.")
        raise HTTPException(status_code=500, detail=f"Gagal melakukan query RAG: {exc}") from exc


@app.get("/documents", response_model=list[DocumentSummary], tags=["Documents"])
def list_documents() -> list[DocumentSummary]:
    vectorstore, _ = _ensure_services()
    return vectorstore.list_documents()


@app.delete("/documents/{filename}", tags=["Documents"])
def delete_document(filename: str) -> dict[str, int | str]:
    vectorstore, _ = _ensure_services()
    deleted = vectorstore.delete_document(filename)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"Dokumen '{filename}' tidak ditemukan di index.")
    return {"filename": filename, "deleted_chunks": deleted}
