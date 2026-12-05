"""Streamlit UI for the retrieval pipeline.

Run with ``streamlit run src/rag_assistant/app.py`` (needs the ``ui`` extra: ``pip install -e ".[ui]"``).

A thin front end over the same pipeline ``cli.py`` drives: build a corpus + embedder once, let the
person pick a search mode and an optional retrieval strategy (reranking, MMR diversity, query
rewriting), run ``guarded_answer`` so an ungrounded question gets "I don't know" instead of a
fabricated answer, and show the cited hits with their scores. Two additions on top of the CLI's
pipeline, both session-scoped: the answerer is wrapped in :class:`~rag_assistant.cache.CachedAnswerer`
so asking the same question twice in one session doesn't redo the work, and a short follow-up like
"how does it handle that?" is expanded with the previous question's words before retrieval (see
:mod:`rag_assistant.history`) instead of being searched as four nearly-contentless words.
"""

from __future__ import annotations

# ``streamlit`` is an optional dependency (the ``ui`` extra, kept out of ``dev`` so CI's ``.[dev]``
# install - and mypy/pytest run against it - never needs it installed, same as the ``vectorstores``
# extra's faiss/chromadb). Unlike those, this whole module is streamlit-shaped, so the ignore goes
# on this one import rather than being threaded through every call site.
import streamlit as st  # type: ignore

# Absolute, not relative, imports: this module is also run directly by ``streamlit run`` and by
# Streamlit's ``AppTest`` harness, neither of which executes it as part of the ``rag_assistant``
# package, so a relative import (``from .cli import ...``) fails with "no known parent package".
# The package must be installed (``pip install -e .``) for this to resolve either way.
from rag_assistant.cache import CachedAnswerer
from rag_assistant.cli import ROOT, make_embedder
from rag_assistant.generate import Answerer, CitedAnswer, ExtractiveAnswerer
from rag_assistant.history import Turn, contextualize_query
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
    answerer: Answerer | None = None,
    history: list[Turn] | None = None,
) -> tuple[list[Hit], CitedAnswer, str]:
    """(hits, cited answer, retrieval query actually used) for one question.

    Dispatches on ``strategy`` the same way ``cli.py`` does. ``history``, if given, is passed
    through :func:`~rag_assistant.history.contextualize_query` first, so a follow-up question is
    retrieved (and answered) using an expanded query while the displayed question stays what the
    person actually typed - the returned retrieval query is for callers that want to show what was
    actually searched for.
    """
    answerer = answerer or ExtractiveAnswerer()
    retrieval_question = contextualize_query(question, history or [])
    if strategy == "diverse (MMR)":
        hits = retriever.search_diverse(retrieval_question, k, mode, candidate_k, lambda_param)
    elif strategy == "rerank":
        candidates = retriever.search(retrieval_question, candidate_k, mode)
        hits = rerank(retrieval_question, candidates, OverlapReranker())[:k]
    elif strategy == "rewrite":
        hits = retriever.search_rewritten(retrieval_question, k, mode)
    else:
        hits = retriever.search(retrieval_question, k, mode)
    dense_hits = hits if mode == "dense" else retriever.search(retrieval_question, 1, "dense")
    cited = guarded_answer(retrieval_question, hits, dense_hits, answerer)
    return hits, cited, retrieval_question


def main() -> None:
    st.set_page_config(page_title="RAG knowledge assistant", layout="centered")
    st.title("RAG knowledge assistant")
    st.caption("Hybrid BM25 + dense retrieval over a small local corpus, with citations and a refusal gate.")

    # Session-scoped, not ``st.cache_resource``: a cache shared across everyone hitting the app
    # would answer one person's question from another person's cached entry, and conversation
    # history is inherently per-session. ``session_state`` survives reruns within one browser tab
    # (every widget interaction reruns the script) but starts fresh for a new session, which is
    # the right lifetime for both a cost-control cache and a follow-up's conversational context.
    if "answerer" not in st.session_state:
        st.session_state.answerer = CachedAnswerer(ExtractiveAnswerer())
    if "history" not in st.session_state:
        st.session_state.history = []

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
        use_history = st.checkbox("History-aware follow-ups", value=True)

        stats = st.session_state.answerer.stats
        st.header("Cache / cost control")
        st.metric("Cache hit rate", f"{stats.hit_rate:.0%}", help=f"{stats.hits} hits / {stats.total} answers")
        cost_per_call = st.number_input(
            "Assumed $ per answer call (for an LLM answerer; ExtractiveAnswerer is free)",
            min_value=0.0,
            value=0.002,
            step=0.001,
            format="%.4f",
        )
        st.caption(f"Estimated avoided calls cost: ${stats.estimated_savings(cost_per_call):.4f}")
        if st.button("Clear cache and conversation"):
            st.session_state.answerer.clear()
            st.session_state.history = []

    retriever = _load_retriever(embedder_name)

    question = st.text_input("Ask a question about the corpus", value="Why normalise vectors to unit length?")
    if not st.button("Ask") or not question.strip():
        return

    history = st.session_state.history if use_history else []
    hits_before = st.session_state.answerer.stats.hits
    hits, cited, retrieval_question = run_pipeline(
        retriever, question, mode, k, strategy, candidate_k, lambda_param, st.session_state.answerer, history
    )
    was_cache_hit = st.session_state.answerer.stats.hits > hits_before
    st.session_state.history.append(Turn(question, cited.text))

    if retrieval_question != question:
        st.caption(f"Searched for: “{retrieval_question}” (expanded from conversation history)")
    if was_cache_hit:
        st.caption("Served from cache - no answerer call made.")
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
