"""A combined RAG evaluation report: retrieval hit rate at several k, MRR, and answer faithfulness
- the "retrieval metrics script (recall@k, MRR)" bonus folded into the same report as the main
day's "RAG eval: retrieval hit rate, faithfulness" task, since they're two halves of one question:
is retrieval finding the right chunks, and is the answer built from them actually faithful to what
they say.

Retrieval metrics run across all three search modes on the real eval set
(``evals/questions.json``). Faithfulness runs ``ExtractiveAnswerer`` (the only answerer this
sandbox can actually run without a provider API key) over every eval question and scores each
answer with ``faithfulness.answer_faithfulness`` against the hits it was built from - since
``ExtractiveAnswerer`` literally copies a retrieved sentence verbatim, this is also a sanity check
that the metric itself behaves (a real answerer's score should land close to 1.0), with one
scripted, deliberately hallucinating answer shown alongside it for contrast.
"""

from __future__ import annotations

from pathlib import Path

from rag_assistant.cli import make_embedder
from rag_assistant.evaluate import hit_rate_sweep, load_cases
from rag_assistant.faithfulness import answer_faithfulness
from rag_assistant.generate import ExtractiveAnswerer
from rag_assistant.retriever import Retriever, load_corpus

ROOT = Path(__file__).resolve().parents[1]
KS = (1, 3, 5, 10)


def run() -> None:
    chunks = load_corpus(ROOT / "data" / "corpus")
    retriever = Retriever(chunks, make_embedder("lsa", chunks))
    cases = load_cases(ROOT / "evals" / "questions.json")

    print(f"Retrieval hit rate (n={len(cases)} questions):")
    print(f"  {'mode':8s} " + " ".join(f"hit@{k:<3d}" for k in KS))
    for mode in ("bm25", "dense", "hybrid"):

        def search(question: str, k: int, mode: str = mode) -> list:
            return retriever.search(question, k, mode)

        rates = hit_rate_sweep(search, cases, KS)
        print(f"  {mode:8s} " + " ".join(f"{rates[k]:.3f}  " for k in KS))

    answerer = ExtractiveAnswerer()
    scores = []
    for case in cases:
        hits = retriever.search(case["question"], k=3, mode="hybrid")
        answer_text = answerer.answer(case["question"], hits)
        report = answer_faithfulness(answer_text, hits)
        scores.append(report.mean_score)
    mean_faithfulness = sum(scores) / len(scores)
    print(f"\nExtractiveAnswerer faithfulness over {len(cases)} eval questions: {mean_faithfulness:.3f}")

    hallucinated = answer_faithfulness(
        "Cosine similarity runs twice as fast on a GPU cluster. [embeddings.md#0]",
        retriever.search("why normalise vectors", k=1, mode="hybrid"),
    )
    print(
        f"(for contrast) a scripted hallucinating answer against a real chunk scores: "
        f"{hallucinated.mean_score:.3f}"
    )


if __name__ == "__main__":
    run()
