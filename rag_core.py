"""
Retrieval and citation helpers used by app.py.

This module has no third-party imports, so the logic that decides what is
retrieved and how sources are cited can be tested without installing
LangChain, ChromaDB, FastEmbed or Ollama.
"""

import os

# ── Retrieval settings ─────────────────────────────────────────────────────────
TOP_K = 5               # number of chunks returned by the retriever
SCORE_THRESHOLD = 0.1   # minimum relevance score for a chunk to be kept

# ── Citation settings ──────────────────────────────────────────────────────────
EXCERPT_CHARS = 250     # length of the excerpt shown under each source

# ── Prompt ─────────────────────────────────────────────────────────────────────
# Strictly grounds the model in retrieved context to limit hallucinations.
# Uses Mistral's instruction format: <s>[INST]...[/INST]</s>
NO_ANSWER = "The document does not contain information about this topic."

RAG_PROMPT_TEMPLATE = (
    "<s>[INST] You are a helpful assistant. "
    "Answer the question using ONLY the information provided in the context below. "
    "If the answer is not present in the context, reply with exactly: "
    f"'{NO_ANSWER}' [/INST]</s>\n\n"
    "[INST]\nQuestion: {input}\n\nContext:\n{context}\n\nAnswer:\n[/INST]"
)


def make_retriever(vector_store, k=TOP_K, score_threshold=SCORE_THRESHOLD):
    """Return a similarity retriever that keeps at most `k` chunks scoring
    at least `score_threshold`."""
    return vector_store.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": k, "score_threshold": score_threshold},
    )


def format_sources(docs, excerpt_chars=EXCERPT_CHARS):
    """
    Turn retrieved chunks into the `sources` list returned by POST /ask.

    - One entry per (file name, page): several chunks from the same page are
      cited once, in retrieval order.
    - `source` is the file name only, never the server-side path.
    - `page` is 1-based (PDFPlumberLoader stores 0-based page numbers), or
      None when the chunk has no page number.
    - `excerpt` is the start of the chunk text, trimmed.
    """
    seen = set()
    sources = []
    for doc in docs:
        raw_page = doc.metadata.get("page")
        source_name = os.path.basename(doc.metadata.get("source", "unknown"))
        page_num = (raw_page + 1) if isinstance(raw_page, int) else None
        key = (source_name, page_num)
        if key in seen:
            continue
        seen.add(key)
        sources.append({
            "source": source_name,
            "page": page_num,
            "excerpt": doc.page_content[:excerpt_chars].strip(),
        })
    return sources
