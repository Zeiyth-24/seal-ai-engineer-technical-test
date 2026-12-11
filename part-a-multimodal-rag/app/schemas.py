from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    filename: str
    pages_processed: int
    chunks_created: int
    duration_seconds: float
    message: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Pertanyaan user terhadap dokumen.")
    top_k: int = Field(default=6, ge=1, le=20, description="Jumlah chunk context yang diambil.")
    filename: str | None = Field(
        default=None,
        description="Filter opsional berdasarkan nama file PDF tertentu.",
    )


class SourceChunk(BaseModel):
    filename: str
    page: int
    section: str
    score: float
    snippet: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    pages: list[int]
    sources: list[SourceChunk]


class DocumentSummary(BaseModel):
    filename: str
    chunks_count: int
    pages: list[int]


class HealthResponse(BaseModel):
    status: str
    collection: str
    total_chunks: int
    indexed_documents: list[str]
