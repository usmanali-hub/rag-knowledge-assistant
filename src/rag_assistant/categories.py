"""Assigns each corpus document a ``category``, for metadata filtering.

A real corpus usually comes with its own categories already (a folder structure, a CMS tag, a
customer-facing product area); this project's corpus is 20 flat markdown files with no such
structure, so this module supplies one explicitly rather than pretending metadata filtering can be
demonstrated with no metadata to filter on. The mapping is small, hand-written and exhaustive by
design - a document not in it is a bug to fix, not a case to silently default around (see
``category_for``) - rather than a classifier, since the point here is the filtering mechanism, not
document classification.
"""

from __future__ import annotations

# filename (without extension) -> category. Grouped by what a real reader would actually want to
# scope a search to: retrieval-stack internals, the surrounding LLM-application concerns, and
# general backend/infra topics that happen to share this corpus but aren't about RAG at all.
CATEGORIES: dict[str, str] = {
    "bm25": "retrieval",
    "chunking": "retrieval",
    "embeddings": "retrieval",
    "hybrid-search": "retrieval",
    "rag-basics": "retrieval",
    "vector-databases": "retrieval",
    "agents": "llm",
    "fine-tuning": "llm",
    "prompt-safety": "llm",
    "tokenization": "llm",
    "evaluation": "llm",
    "api-design": "infra",
    "caching": "infra",
    "ci-cd": "infra",
    "docker-basics": "infra",
    "kubernetes": "infra",
    "monitoring": "infra",
    "rate-limits": "infra",
    "sql-indexes": "infra",
    "python-typing": "infra",
}


def category_for(filename: str) -> str:
    """The category for a corpus filename (with or without its extension).

    Raises ``KeyError`` for a filename this module doesn't know about, rather than returning a
    generic "uncategorised" default - a silent default would make a newly added corpus document
    invisible to every category filter without anyone noticing, which defeats the point of having
    categories at all.
    """
    stem = filename.rsplit(".", 1)[0]
    try:
        return CATEGORIES[stem]
    except KeyError:
        raise KeyError(
            f"no category registered for {filename!r}; add it to CATEGORIES"
        ) from None
