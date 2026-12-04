"""Measures whether query rewriting actually helps, on a golden set built to contain the cases it
targets.

``evals/golden_questions.json`` (30 questions) is split evenly into three groups: ``abbreviation``
(queries phrased with RAG/LLM/CI/CD/DB/k8s/API-style shorthand), ``decomposition`` (two questions
joined by "and"/"vs"), and ``plain`` (ordinary phrasing, included as a control - rewriting
shouldn't need to help, or hurt, questions it has no variant to offer for). This runs
``Retriever.search`` (plain hybrid) against ``Retriever.search_rewritten`` on every group and
reports recall@3/MRR for each, so the README's claim about query rewriting is a measured number,
not an assumption.
"""

from __future__ import annotations

import json
from pathlib import Path

from rag_assistant.cli import make_embedder
from rag_assistant.evaluate import Case, evaluate
from rag_assistant.retriever import Retriever, load_corpus

ROOT = Path(__file__).resolve().parents[1]


def run() -> dict[str, dict[str, dict[str, float]]]:
    chunks = load_corpus(ROOT / "data" / "corpus")
    retriever = Retriever(chunks, make_embedder("lsa", chunks))
    cases: list[Case] = json.loads((ROOT / "evals" / "golden_questions.json").read_text())

    results: dict[str, dict[str, dict[str, float]]] = {}
    for group in ("abbreviation", "decomposition", "plain"):
        group_cases = [c for c in cases if c.get("type") == group]
        plain = evaluate(lambda q, k: retriever.search(q, k, "hybrid"), group_cases)
        rewritten = evaluate(lambda q, k: retriever.search_rewritten(q, k, "hybrid"), group_cases)
        results[group] = {"plain": plain, "rewritten": rewritten}
        print(f"{group} ({len(group_cases)} questions):")
        print(f"  plain      recall@3={plain['recall@3']:.3f}  mrr={plain['mrr']:.3f}")
        print(f"  rewritten  recall@3={rewritten['recall@3']:.3f}  mrr={rewritten['mrr']:.3f}")

    return results


if __name__ == "__main__":
    run()
