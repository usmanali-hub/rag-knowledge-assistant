"""Streamlit UI for the retrieval pipeline.

Run with ``streamlit run src/rag_assistant/app.py`` (needs the ``ui`` extra: ``pip install -e ".[ui]"``).

A thin front end over the same pipeline ``cli.py`` drives: build a corpus + embedder once, let the
person pick a search mode and an optional retrieval strategy (reranking, MMR diversity, query
rewriting), run ``guarded_answer`` so an ungrounded question gets "I don't know" instead of a
fabricated answer, and show the cited hits with their scores.
"""

from __future__ import annotations

# ``streamlit`` is an optional dependency (the ``ui`` extra, kept out of ``dev`` so CI's ``.[dev]``
# install - and mypy/pytest run against it - never needs it installed, same as the ``vectorstores``
# extra's faiss/chromadb). Unlike those, this whole module is streamlit-shaped, so the ignore goes
# on this one import rather than being threaded through every call site.
import streamlit as st  # type: ignore[import-not-found]

# Absolute, not relative, imports: this module is also run directly by ``streamlit run`` and by
# Streamlit's ``AppTest`` harness, neither of which executes it as part of the ``rag_assistant``
# package, so a relative import (``from .cli import ...``) fails with "no known parent package".
# The package must be installed (``pip install -e .``) for this to resolve either way.
from rag_assistant.cli import ROOT, make_embedder
from rag_assistant.generate import CitedAnswer, ExtractiveAnswerer
from rag_assistant.refusal import guarded_answer
from rag_assistant.rerank import OverlapReranker, rerank
from rag_assistant.retriever import Hit, Retriever, load_corpus


@st.cache_resource(show_spinner="Building the index...")  # type: ignore[untyped-decorator]
def _load_retriever(embedder_name: str) -> Retriever:
    chunks = load_corpus(ROOT / "data" / "corpus")
    return Retriever(chunks, make_embedder(embedder_name, chunks))


def run_pipeline(
    retriever: Retriever,
    question: str,
    mode: str,
    k: int,
    strategy: str,
    candidate_k: int,
    lambda_param: float,
) -> tuple[list[Hit], CitedAnswer]:
    """(hits, cited answer) for one question, dispatching on ``strategy`` the same way ``cli.py`` does."""
    if strategy == "diverse (MMR)":
        hits = retriever.search_diverse(question, k, mode, candidate_k, lambda_param)
    elif strategy == "rerank":
        candidates = retriever.search(question, candidate_k, mode)
        hits = rerank(question, candidates, OverlapReranker())[:k]
    elif strategy == "rewrite":
        hits = retriever.search_rewritten(question, k, mode)
    else:
        hits = retriever.search(question, k, mode)
    dense_hits = hits if mode == "dense" else retriever.search(question, 1, "dense")
    cited = guarded_answer(question, hits, dense_hits, ExtractiveAnswerer())
    return hits, cited


def main() -> None:
    st.set_page_config(page_title="RAG knowledge assistant", layout="centered")
    st.title("RAG knowledge assistant")
    st.caption("Hybrid BM25 + dense retrieval over a small local corpus, with citations and a refusal gate.")

    with st.sidebar:
        st.header("Settings")
        embedder_name = st.selectbox("Embedder", ["lsa", "hashing"], index=0)
        mode = st.selectbox("Search mode", ["hybrid", "bm25", "dense"], index=0)
        strategy = st.selectbox("Retrieval strategy", ["top-k", "rerank", "diverse (MMR)", "rewrite"], index=0)
        k = st.slider("Results (k)", min_value=1, max_value=10, value=3)
        candidate_k = st.slider("Candidate pool (for rerank / MMR)", min_value=k, max_value=20, value=max(10, k))
        lambda_param = st.slider(
            "MMR lambda (1.0 = pure relevance, 0.0 = pure diversity)", 0.0, 1.0, 0.5, 0.05
        )

    retriever = _load_retriever(embedder_name)

    question = st.text_input("Ask a question about the corpus", value="Why normalise vectors to unit length?")
    if not st.button("Ask") or not question.strip():
        return

    hits, cited = run_pipeline(retriever, question, mode, k, strategy, candidate_k, lambda_param)

    if cited.hallucinated:
        st.warning(f"Unsupported citation(s): {[c.chunk_id for c in cited.hallucinated]}")
    st.markdown(f"### Answer\n{cited.text}")
    if hits:
        st.markdown(f"Grounded: **{cited.fully_grounded}**")
        st.markdown("### Sources")
        for h in hits:
            with st.expander(f"{h.chunk.id}  (score {h.score:.3f})"):
                st.write(h.chunk.text)
    else:
        st.info("No sources retrieved for this question.")


if __name__ == "__main__":
    main()
