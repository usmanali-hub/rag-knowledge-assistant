"""Measures a score threshold for deciding when to say "I don't know" instead of answering.

A retriever always returns its k best-scoring chunks, even for a question the corpus has nothing
to do with - "best" is relative to the other chunks, not to the question, so a weak match still
comes back looking like a normal result. The only signal available for telling those apart is the
score itself: an in-corpus question's top hit should score noticeably higher than an
out-of-corpus one's, because something in the corpus genuinely overlaps with it.

This script measures that gap directly rather than guessing a threshold: it runs the top-1 score
for every question in the real eval set (all genuinely answerable from the corpus) against the
top-1 score for a set of questions about topics the corpus never discusses, and reports the two
distributions plus a threshold that separates them. `rag_assistant.refusal.DEFAULT_MIN_SCORE` is
set from this script's output, not picked by hand.

It uses **dense** (cosine similarity) scores for this, not hybrid's. Hybrid's score comes from
reciprocal rank fusion, which scores by *rank position* (1/(k+rank)) - every query's top-1 result
gets nearly the same score regardless of how well it actually matches, because something is always
rank 1. That makes hybrid's own score nearly useless as a relevance signal (confirmed below: it
does not separate the two distributions at all). Cosine similarity, by contrast, is bounded and
directly reflects how close the match actually is, so it is what a refusal decision should be
based on even when the answer itself is produced via hybrid search.
"""

from __future__ import annotations

from pathlib import Path

from rag_assistant.cli import make_embedder
from rag_assistant.evaluate import load_cases
from rag_assistant.retriever import Retriever, load_corpus

ROOT = Path(__file__).resolve().parents[1]

# None of these topics are covered anywhere in data/corpus (an LLM/RAG engineering corpus), so a
# well-behaved retriever's top score on them should sit well below any genuine in-corpus question.
#
# Deliberately written without contractions ("What is", not "What's"). `tokenize` (text.py) splits
# on `[a-z0-9]+`, so a contraction like "what's" becomes two tokens, "what" and "s" - "what" is a
# stopword and gets dropped, but the stray "s" is not, and it is common enough across the corpus
# (inside other contractions) that it alone produces a spurious keyword match. That's a real
# tokenizer gap, not a refusal-logic one: confirmed by checking that it goes away once the
# apostrophe is gone, so it's avoided here rather than quietly baked into the measured threshold.
OUT_OF_CORPUS_QUESTIONS = [
    "What is the capital of France?",
    "How do you bake sourdough bread?",
    "Who won the 1998 soccer World Cup?",
    "What is a good recipe for chicken curry?",
    "How tall is Mount Kilimanjaro?",
    "What are the rules of chess castling?",
    "How do you change a car engine oil filter?",
    "What is the life cycle of a butterfly?",
    "When was the Eiffel Tower built?",
    "How do you knit a scarf?",
]


def run() -> dict[str, object]:
    chunks = load_corpus(ROOT / "data" / "corpus")
    retriever = Retriever(chunks, make_embedder("lsa", chunks))

    in_corpus_cases = load_cases(ROOT / "evals" / "questions.json")
    in_corpus_scores = [
        retriever.search(c["question"], k=1, mode="dense")[0].score for c in in_corpus_cases
    ]
    out_of_corpus_scores = [
        retriever.search(q, k=1, mode="dense")[0].score for q in OUT_OF_CORPUS_QUESTIONS
    ]
    # Shown for contrast: hybrid's own score barely moves between the two sets (see the module
    # docstring), which is why the threshold below is measured on dense scores instead.
    hybrid_in_corpus = [
        retriever.search(c["question"], k=1, mode="hybrid")[0].score for c in in_corpus_cases
    ]
    hybrid_out_of_corpus = [
        retriever.search(q, k=1, mode="hybrid")[0].score for q in OUT_OF_CORPUS_QUESTIONS
    ]

    worst_in_corpus = min(in_corpus_scores)
    best_out_of_corpus = max(out_of_corpus_scores)
    separates_cleanly = worst_in_corpus > best_out_of_corpus

    # The two distributions overlap here (some short, generic out-of-corpus questions - "When was
    # the Eiffel Tower built?" - coincidentally score high against an LSA space fit on only ~20
    # small documents), so no threshold perfectly separates them. Given that, this picks a
    # threshold that protects recall over precision: a small margin *below* the worst genuine
    # in-corpus score, so a real question is never refused, at the cost of still answering a
    # handful of out-of-corpus questions that happen to score unusually high. A larger or more
    # topically diverse corpus would widen the gap and let a stricter threshold work without that
    # tradeoff.
    threshold = worst_in_corpus * 0.9
    caught = sum(1 for s in out_of_corpus_scores if s < threshold)

    print(f"in-corpus top-1 dense scores:      min={worst_in_corpus:.4f} max={max(in_corpus_scores):.4f}")
    print(
        f"out-of-corpus top-1 dense scores:  min={min(out_of_corpus_scores):.4f} "
        f"max={best_out_of_corpus:.4f}"
    )
    print(
        f"(for contrast) hybrid top-1 scores: in-corpus "
        f"[{min(hybrid_in_corpus):.4f}, {max(hybrid_in_corpus):.4f}] vs out-of-corpus "
        f"[{min(hybrid_out_of_corpus):.4f}, {max(hybrid_out_of_corpus):.4f}]"
    )
    print(f"dense distributions separate cleanly: {separates_cleanly}")
    print(f"chosen threshold (favors recall): {threshold:.4f}")
    print(
        f"-> refuses {caught}/{len(out_of_corpus_scores)} out-of-corpus questions, "
        f"0/{len(in_corpus_scores)} genuine questions wrongly refused"
    )

    return {
        "worst_in_corpus": worst_in_corpus,
        "best_out_of_corpus": best_out_of_corpus,
        "threshold": threshold,
        "separates_cleanly": separates_cleanly,
        "out_of_corpus_caught": caught,
    }


if __name__ == "__main__":
    run()
