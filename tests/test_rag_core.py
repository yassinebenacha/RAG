"""Tests for the retrieval and citation path (rag_core.py).

These use small fakes instead of ChromaDB / LangChain documents, so they run
with pytest alone: no model download, no Ollama.
"""

from types import SimpleNamespace

import pytest

import rag_core
from rag_core import (
    NO_ANSWER,
    RAG_PROMPT_TEMPLATE,
    format_sources,
    make_retriever,
)


def chunk(text, source="pdf/report.pdf", page=0):
    """A stand-in for a LangChain Document."""
    metadata = {"source": source}
    if page is not None:
        metadata["page"] = page
    return SimpleNamespace(page_content=text, metadata=metadata)


class FakeVectorStore:
    """Records the arguments passed to as_retriever()."""

    def __init__(self):
        self.calls = []

    def as_retriever(self, **kwargs):
        self.calls.append(kwargs)
        return "retriever"


# ── Retrieval ──────────────────────────────────────────────────────────────────

def test_make_retriever_uses_score_threshold_search_with_defaults():
    store = FakeVectorStore()

    assert make_retriever(store) == "retriever"
    assert store.calls == [{
        "search_type": "similarity_score_threshold",
        "search_kwargs": {"k": 5, "score_threshold": 0.1},
    }]


def test_make_retriever_passes_custom_k_and_threshold():
    store = FakeVectorStore()

    make_retriever(store, k=2, score_threshold=0.5)

    assert store.calls[0]["search_kwargs"] == {"k": 2, "score_threshold": 0.5}


def test_defaults_match_documented_values():
    # README: "similarity search · top-5 chunks · threshold 0.1"
    assert rag_core.TOP_K == 5
    assert rag_core.SCORE_THRESHOLD == 0.1


# ── Citations ──────────────────────────────────────────────────────────────────

def test_page_numbers_are_one_based():
    sources = format_sources([chunk("Intro", page=0), chunk("Later", page=4)])

    assert [s["page"] for s in sources] == [1, 5]


def test_source_is_file_name_without_server_path():
    sources = format_sources([chunk("x", source="/srv/app/pdf/Big Data.pdf")])

    assert sources[0]["source"] == "Big Data.pdf"


def test_chunks_from_same_page_are_cited_once_in_retrieval_order():
    docs = [
        chunk("first chunk of page 3", page=2),
        chunk("page 1", page=0),
        chunk("second chunk of page 3", page=2),
    ]

    sources = format_sources(docs)

    assert [(s["source"], s["page"]) for s in sources] == [
        ("report.pdf", 3),
        ("report.pdf", 1),
    ]
    # The excerpt comes from the first chunk retrieved for that page.
    assert sources[0]["excerpt"] == "first chunk of page 3"


def test_same_page_number_in_different_files_is_kept():
    sources = format_sources([
        chunk("a", source="pdf/a.pdf", page=0),
        chunk("b", source="pdf/b.pdf", page=0),
    ])

    assert [s["source"] for s in sources] == ["a.pdf", "b.pdf"]


def test_excerpt_is_truncated_and_trimmed():
    text = "  " + "x" * 400
    sources = format_sources([chunk(text)])

    excerpt = sources[0]["excerpt"]
    assert excerpt == ("  " + "x" * 400)[:250].strip()
    assert len(excerpt) <= rag_core.EXCERPT_CHARS


@pytest.mark.parametrize("page", [None, "3"])
def test_missing_or_non_integer_page_gives_none(page):
    sources = format_sources([chunk("x", page=page)])

    assert sources[0]["page"] is None


def test_missing_source_is_reported_as_unknown():
    doc = SimpleNamespace(page_content="x", metadata={"page": 0})

    assert format_sources([doc])[0]["source"] == "unknown"


def test_no_retrieved_chunks_gives_no_sources():
    assert format_sources([]) == []


# ── Prompt ─────────────────────────────────────────────────────────────────────

def test_prompt_has_the_placeholders_the_chain_fills():
    assert "{input}" in RAG_PROMPT_TEMPLATE
    assert "{context}" in RAG_PROMPT_TEMPLATE


def test_prompt_tells_the_model_the_exact_refusal_sentence():
    assert NO_ANSWER == "The document does not contain information about this topic."
    assert f"'{NO_ANSWER}'" in RAG_PROMPT_TEMPLATE
