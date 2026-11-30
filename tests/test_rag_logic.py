"""Runs the full retrieval + prompting path with fake embeddings and a fake LLM,
so it needs no model download and no API key."""

import os
import sys

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.rag_logic import RAGAssistant, format_passages, format_sources  # noqa: E402


def make_assistant(reply="Answer [1]"):
    return RAGAssistant(embeddings=DeterministicFakeEmbedding(size=32), llm=FakeListChatModel(responses=[reply]))


def test_not_ready_without_documents():
    a = make_assistant()
    assert a.ask("anything")["sources"] == []


def test_ask_returns_page_level_sources():
    a = make_assistant()
    a.ingest_documents([
        Document(page_content="Sleep consolidates memory.", metadata={"source": "/tmp/a.pdf", "page": 0}),
        Document(page_content="Forgetting reduces interference.", metadata={"source": "/tmp/b.pdf", "page": 3}),
    ])
    result = a.ask("What does forgetting do?")
    assert result["answer"] == "Answer [1]"
    assert {"source": "b.pdf", "page": 4} in result["sources"]  # 0-based page -> 1-based for readers
    assert result["passages"][0]["n"] == 1


def test_reset_clears_store():
    a = make_assistant()
    a.ingest_documents([Document(page_content="text", metadata={"source": "x.pdf", "page": 0})])
    a.reset()
    assert not a.is_ready


def test_formatting_helpers():
    docs = [Document(page_content="hello", metadata={"source": "dir/p.pdf", "page": 1})]
    assert format_passages(docs).startswith("[1] (p.pdf, p.2)")
    assert format_sources([{"source": "p.pdf", "page": 3}, {"source": "p.pdf", "page": 1}]) == "p.pdf (p. 1, 3)"
