"""Query rewriting: turning one query into several, so retrieval isn't at the mercy of exactly
how the question happened to be phrased.

Two rewrites, both deterministic and offline (no LLM call - a real rewriter would normally ask a
model to paraphrase the query, but this project's corpus and eval questions are small and
domain-specific enough that explicit rules cover the actual gap, and an LLM call would need one of
the API keys this sandbox doesn't have):

1. **Abbreviation expansion** (``ABBREVIATIONS``): this corpus mixes an abbreviation and its full
   term across different documents - "RAG" vs. "retrieval augmented generation", "LLM" vs. "large
   language model", "CI" vs. "continuous integration". BM25 and the hashing embedder both match on
   exact tokens, so a query using one form can miss a passage that only uses the other. Expansion
   adds a variant with abbreviations spelled out (and vice versa), rather than silently rewriting
   the query in place, so the original phrasing is still searched too.

2. **Decomposition**: a query joining two questions with "and"/"vs"/"versus" ("FAISS vs Chroma for
   this project?") is really two separate lexical targets, each of which could be a strong match
   for different, unrelated chunks that score poorly against the *combined* query's diluted term
   overlap. Splitting at those connectives and searching each half separately (then fusing) lets
   each half find its own best matches.

``search_rewritten`` runs every variant through the retriever and fuses the rankings with
:func:`rag_assistant.retriever.reciprocal_rank_fusion` (already used for BM25/dense fusion) -
multiple query rewrites getting merged the same way multiple retrieval modes already do.
"""

from __future__ import annotations

import re

from .text import tokenize

# Deliberately small and specific to this corpus's own vocabulary (confirmed by reading
# data/corpus's 20 documents), the same "explicit, hand-written, not guessed" approach as
# categories.py - a general-purpose abbreviation dictionary would just as easily introduce wrong
# expansions for terms this corpus doesn't use that way.
ABBREVIATIONS: dict[str, str] = {
    "rag": "retrieval augmented generation",
    "llm": "large language model",
    "llms": "large language models",
    "db": "database",
    "dbs": "databases",
    "ci": "continuous integration",
    "cd": "continuous deployment",
    "k8s": "kubernetes",
    "api": "application programming interface",
    "apis": "application programming interfaces",
}
_EXPANSIONS_TO_ABBREVIATIONS = {v: k for k, v in ABBREVIATIONS.items()}

_CONNECTIVES = re.compile(r"\s+(?:and|vs\.?|versus|or)\s+", re.IGNORECASE)


def expand_abbreviations(query: str) -> str | None:
    """Return a variant of ``query`` with any known abbreviation spelled out, or ``None`` if no
    abbreviation (or its full form) appears - so a caller can tell "no variant was needed" apart
    from "the variant happens to equal the original".
    """
    tokens = tokenize(query, drop_stopwords=False)
    changed = False
    rewritten_words = []
    for token in tokens:
        if token in ABBREVIATIONS:
            rewritten_words.append(ABBREVIATIONS[token])
            changed = True
        else:
            rewritten_words.append(token)
    if changed:
        return " ".join(rewritten_words)

    # Also try the reverse: a query using the full term gets an abbreviated variant, by replacing
    # the longest known expansion phrase present as a substring of the (lowercased) query.
    lowered = query.lower()
    for expansion, abbreviation in sorted(
        _EXPANSIONS_TO_ABBREVIATIONS.items(), key=lambda pair: -len(pair[0])
    ):
        if expansion in lowered:
            return lowered.replace(expansion, abbreviation)
    return None


def decompose(query: str) -> list[str]:
    """Split ``query`` at connectives ("and"/"or"/"vs"/"versus") into separate sub-questions.

    Returns an empty list (not ``[query]``) when there's nothing to split, so a caller can tell
    "this query decomposes into N parts" apart from "decomposition was a no-op".
    """
    parts = [p.strip() for p in _CONNECTIVES.split(query) if p.strip()]
    return parts if len(parts) > 1 else []


def rewrite_queries(query: str) -> list[str]:
    """All variants worth searching for ``query``: the original, plus any abbreviation expansion
    and any decomposed sub-questions, de-duplicated while preserving order.
    """
    variants = [query]
    expanded = expand_abbreviations(query)
    if expanded is not None:
        variants.append(expanded)
    variants.extend(decompose(query))

    seen: set[str] = set()
    unique: list[str] = []
    for v in variants:
        key = v.strip().lower()
        if key not in seen:
            seen.add(key)
            unique.append(v)
    return unique
