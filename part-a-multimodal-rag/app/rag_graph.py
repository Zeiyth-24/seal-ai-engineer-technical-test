import logging
import re
import time
from typing import TypedDict

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph

from app.config import Settings
from app.schemas import QueryResponse, SourceChunk
from app.vectorstore import VectorStoreService

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
Kamu adalah asisten AI analis dokumen keuangan dan korporat yang menjawab pertanyaan HANYA berdasarkan konteks dokumen yang diberikan.

Aturan jawaban:
1. Jawab dalam Bahasa Indonesia yang jelas, terstruktur, dan langsung menjawab inti pertanyaan.
2. Jika pertanyaan bersifat ya/tidak (mis. apakah boleh dilakukan pada jam tertentu), nyatakan kesimpulan tegas di kalimat pertama ("Tidak boleh..." atau "Boleh..."), lalu sertakan dasar ketentuannya dari konteks.
3. Pertahankan seluruh angka, persentase, satuan (mis. Rp juta / Rp triliun), dan poin daftar secara akurat sesuai konteks. Jangan mengarang atau mengubah angka.
4. Selalu sertakan rujukan halaman sumber di dalam jawaban (mis. "Berdasarkan Halaman 7, ...").
5. Jika informasi yang ditanyakan tidak ditemukan dalam konteks yang tersedia, katakan dengan jujur bahwa informasi tersebut tidak tersedia di dokumen yang diindeks.
"""


class RAGState(TypedDict):
    question: str
    top_k: int
    filename: str | None
    retrieved: list[tuple[Document, float]]
    answer: str
    sources: list[SourceChunk]
    pages: list[int]


class RAGPipeline:
    def __init__(self, settings: Settings, vectorstore: VectorStoreService) -> None:
        self._vectorstore = vectorstore
        self._llm = ChatGoogleGenerativeAI(
            model=settings.gemini_chat_model,
            google_api_key=settings.gemini_api_key,
            temperature=0.0,
        )
        self._graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(RAGState)
        builder.add_node("retrieve", self._retrieve_node)
        builder.add_node("generate", self._generate_node)

        builder.add_edge(START, "retrieve")
        builder.add_edge("retrieve", "generate")
        builder.add_edge("generate", END)
        return builder.compile()

    def _retrieve_node(self, state: RAGState) -> dict:
        retrieved = self._vectorstore.search(
            query=state["question"],
            top_k=state["top_k"],
            filename=state.get("filename"),
        )
        sources: list[SourceChunk] = []
        pages_seen: set[int] = set()

        for doc, score in retrieved:
            page = int(doc.metadata.get("page", 0))
            if page > 0:
                pages_seen.add(page)
            snippet = doc.page_content[:350].strip()
            if len(doc.page_content) > 350:
                snippet += "..."
            sources.append(
                SourceChunk(
                    filename=str(doc.metadata.get("source", "unknown")),
                    page=page,
                    section=str(doc.metadata.get("section", "")),
                    score=round(float(score), 4),
                    snippet=snippet,
                )
            )

        return {
            "retrieved": retrieved,
            "sources": sources,
            "pages": sorted(pages_seen),
        }

    def _generate_node(self, state: RAGState) -> dict:
        retrieved = state["retrieved"]
        if not retrieved:
            return {
                "answer": "Belum ada dokumen yang diindeks atau tidak ditemukan konteks yang relevan untuk menjawab pertanyaan tersebut."
            }

        context_blocks = [
            f"--- Sumber {idx} (Halaman {doc.metadata.get('page', '?')}, Bagian: {doc.metadata.get('section', '-')}) ---\n"
            f"{doc.page_content}"
            for idx, (doc, _score) in enumerate(retrieved, start=1)
        ]
        combined_context = "\n\n".join(context_blocks)

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Konteks Dokumen:\n{combined_context}\n\n"
                    f"Pertanyaan User:\n{state['question']}"
                )
            ),
        ]
        response = None
        for attempt in range(4):
            try:
                response = self._llm.invoke(messages)
                break
            except Exception as exc:
                err_str = str(exc)
                if ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str) and attempt < 3:
                    match = re.search(r"retryDelay['\"]?\s*:\s*['\"]?(\d+)", err_str)
                    delay = min(65.0, float(match.group(1)) + 2.0) if match else 20.0
                    logger.warning("Rate limit (429) saat generate jawaban, menunggu %.1fs...", delay)
                    time.sleep(delay)
                else:
                    raise

        assert response is not None
        content = response.content
        if isinstance(content, str):
            answer_text = content
        elif isinstance(content, list):
            text_parts = [
                part["text"]
                for part in content
                if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
            ]
            answer_text = "\n".join(text_parts) if text_parts else str(content)
        else:
            answer_text = str(content)
        return {"answer": answer_text.strip()}

    def invoke(self, question: str, top_k: int = 6, filename: str | None = None) -> QueryResponse:
        final_state = self._graph.invoke(
            {
                "question": question,
                "top_k": top_k,
                "filename": filename,
                "retrieved": [],
                "answer": "",
                "sources": [],
                "pages": [],
            }
        )
        return QueryResponse(
            question=question,
            answer=final_state["answer"],
            pages=final_state["pages"],
            sources=final_state["sources"],
        )
