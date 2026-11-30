"""Core RAG logic shared by the Streamlit app and the FastAPI backend.

Pipeline:
    PDF -> pages (PyPDFLoader) -> 1000-char chunks with 200-char overlap
        -> MiniLM embeddings (run locally) -> Chroma vector store
    question -> top-k chunks -> Llama 3.1 8B on Groq -> answer + page-level citations

Two modes:
    "answer"  - answer strictly from the retrieved passages (k=5)
    "compare" - contrast what different papers say about the question (k=8)
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass, field

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

ANSWER_PROMPT = ChatPromptTemplate.from_template(
    """You are a careful research assistant. Answer the question using ONLY the numbered passages below.
Cite the passages you rely on in square brackets, e.g. [2]. If the passages do not contain the answer,
reply exactly: "I don't have enough information in the current documents."

Passages:
{context}

Question: {question}"""
)

COMPARE_PROMPT = ChatPromptTemplate.from_template(
    """You are a research analyst. Using ONLY the numbered passages below, compare what the different
documents say about the research query. Point out agreements, conflicting findings, and perspectives
unique to one source. Cite passages in square brackets, e.g. [3]. If the passages are insufficient, say so.

Passages:
{context}

Research query: {question}"""
)

MODES = {"answer": (ANSWER_PROMPT, 5), "compare": (COMPARE_PROMPT, 8)}


def default_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def default_llm(api_key: str | None = None):
    from langchain_groq import ChatGroq

    return ChatGroq(temperature=0, model_name=LLM_MODEL, groq_api_key=api_key or os.getenv("GROQ_API_KEY"))


def format_passages(docs: list[Document]) -> str:
    return "\n\n".join(
        f"[{i}] ({_source_name(d)}, p.{_page(d)})\n{d.page_content}" for i, d in enumerate(docs, start=1)
    )


def _source_name(doc: Document) -> str:
    return os.path.basename(doc.metadata.get("source", "unknown"))


def _page(doc: Document) -> int:
    # PyPDFLoader pages are 0-based; people read 1-based page numbers.
    return int(doc.metadata.get("page", 0)) + 1


@dataclass
class RAGAssistant:
    """Holds one vector store. Create one per user session so uploads never mix between users."""

    embeddings: object = None
    llm: object = None
    persist_directory: str | None = None  # None = in-memory store
    chunk_size: int = 1000
    chunk_overlap: int = 200
    documents: list[str] = field(default_factory=list)
    _store: Chroma | None = None

    def __post_init__(self):
        self.embeddings = self.embeddings or default_embeddings()
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)

    @property
    def is_ready(self) -> bool:
        return self._store is not None

    def reset(self) -> None:
        if self._store is not None:
            self._store.delete_collection()
        self._store = None
        self.documents = []

    def ingest_pdfs(self, paths: list[str], display_names: list[str] | None = None) -> int:
        """Add PDFs to the store. Returns the number of chunks added."""
        pages: list[Document] = []
        for i, path in enumerate(paths):
            name = display_names[i] if display_names else os.path.basename(path)
            for page in PyPDFLoader(path).load():
                page.metadata["source"] = name
                pages.append(page)
            self.documents.append(name)
        return self.ingest_documents(pages)

    def ingest_documents(self, pages: list[Document]) -> int:
        chunks = self.splitter.split_documents(pages)
        if not chunks:
            raise ValueError("No extractable text found. Scanned PDFs need OCR first.")
        if self._store is None:
            self._store = Chroma(
                collection_name=f"papers-{uuid.uuid4().hex[:12]}",
                embedding_function=self.embeddings,
                persist_directory=self.persist_directory,
            )
        self._store.add_documents(chunks)
        return len(chunks)

    def ask(self, question: str, mode: str = "answer") -> dict:
        """Return {"answer", "sources", "passages"}; retrieval runs once and feeds both the LLM and citations."""
        if not self.is_ready:
            return {"answer": "No documents indexed yet. Upload PDFs first.", "sources": [], "passages": []}
        prompt, k = MODES[mode]

        docs = self._store.similarity_search(question, k=k)
        llm = self.llm or default_llm()
        chain = prompt | llm | StrOutputParser()
        answer = chain.invoke({"context": format_passages(docs), "question": question})

        sources = sorted({(_source_name(d), _page(d)) for d in docs})
        passages = [
            {"n": i, "source": _source_name(d), "page": _page(d), "text": d.page_content}
            for i, d in enumerate(docs, start=1)
        ]
        return {"answer": answer, "sources": [{"source": s, "page": p} for s, p in sources], "passages": passages}


def format_sources(sources: list[dict]) -> str:
    by_file: dict[str, list[int]] = {}
    for s in sources:
        by_file.setdefault(s["source"], []).append(s["page"])
    return "; ".join(f"{f} (p. {', '.join(map(str, sorted(p)))})" for f, p in by_file.items())
