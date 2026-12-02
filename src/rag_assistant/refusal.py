"""Deciding when to say "I don't know" instead of answering from a weak match.

A retriever always returns its k best-scoring chunks, even when none of them actually relate to
the question - "best" is only relative to the rest of the corpus. Without a check here, that weak
match flows straight into the prompt and the model (or ``ExtractiveAnswerer``) produces something
that reads like a normal, confident answer anyway.

``DEFAULT_MIN_SCORE`` was measured, not guessed: see ``scripts/refusal_threshold_experiment.py``,
which runs the real eval questions (all genuinely answerable) and a set of out-of-corpus questions
through this project's own retriever and reports where their top-1 **dense** (cosine) scores land.
Dense, not hybrid: hybrid's own score comes from reciprocal rank fusion, which scores by rank
position, not match quality - something is always rank 1, so a hybrid top-1 score looks about the
same whether the match is strong or nonexistent (confirmed in that script's output). Dense cosine
similarity is bounded and reflects how close the match actually is, so it's the signal used here
even when retrieval itself runs in hybrid mode.

The measured threshold favors recall over precision: it sits just below the weakest score any
genuine eval question got, so a real question is never wrongly refused, at the cost of still
answering a handful of out-of-corpus questions whose dense score happens to land unusually high
against this (small, ~20-document) corpus. A larger or more topically diverse corpus would widen
the gap between genuine and irrelevant questions and let a stricter threshold work without that
tradeoff - this number is specific to this corpus's current size and content, not a general
constant.
"""

from __future__ import annotations

from .generate import Answerer, CitedAnswer, answer_with_citations
from .retriever import Hit

DEFAULT_MIN_SCORE = 0.38

I_DONT_KNOW = "I don't know: nothing in the corpus looks closely related to that question."


def should_answer(hits: list[Hit], min_score: float = DEFAULT_MIN_SCORE) -> bool:
    """True if the best hit's dense similarity score clears ``min_score``.

    ``hits`` is expected to come from a dense-scored search (``mode="dense"``), since that score
    is what ``DEFAULT_MIN_SCORE`` was measured against - a hybrid or BM25 ``Hit.score`` is on a
    different scale and would make this threshold meaningless. An empty ``hits`` list (nothing
    retrieved at all, e.g. everything filtered out by a metadata filter) is never answerable.
    """
    if not hits:
        return False
    return hits[0].score >= min_score


def guarded_answer(
    question: str,
    hits: list[Hit],
    dense_hits: list[Hit],
    answerer: Answerer,
    min_score: float = DEFAULT_MIN_SCORE,
) -> CitedAnswer:
    """Like :func:`~rag_assistant.generate.answer_with_citations`, but refuses up front instead of
    asking ``answerer`` to make something of a weak match.

    ``hits`` are what the chosen retrieval mode actually returns to answer from (bm25/dense/
    hybrid); ``dense_hits`` are a dense-mode search over the *same* query, used only to decide
    whether to answer at all (see :func:`should_answer`). They're kept separate because the
    gating signal (dense cosine score) and the retrieval used to build the answer are allowed to
    differ - a project could answer from hybrid results while still gating on dense confidence.
    When the caller already searches in dense mode, ``hits`` and ``dense_hits`` can be the same
    list. Refusing here, before calling ``answerer``, also means an ``LLMAnswerer`` never spends
    an API call on a question the retriever had nothing for.
    """
    if not should_answer(dense_hits, min_score):
        return CitedAnswer(I_DONT_KNOW, citations=[], had_hits=bool(hits))
    return answer_with_citations(question, hits, answerer)
