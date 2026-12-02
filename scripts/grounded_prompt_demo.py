"""Demonstrates the grounded-answer prompt template: why citations alone aren't enough, and how
``build_grounded_prompt`` + ``extract_citations`` catch an answer that cites something it was
never actually given.

Citation syntax ([source#index]) only tells a reader *that* the model claims a source - it says
nothing about whether that source was real. A model (or, here, a scripted stand-in for one) can
produce a perfectly formatted citation for a chunk id that was never in its context at all. This
script runs the same question through three answerers to show what each prompt/check catches:
  1. the loose PROMPT template with a scripted answerer that cites correctly - passes.
  2. the loose PROMPT template with a scripted answerer that invents a citation - caught as
     hallucinated by ``extract_citations``, regardless of which prompt produced it.
  3. ``build_grounded_prompt``'s stricter instructions, shown side by side with the loose one, so
     the difference in what's being *asked for* is visible even though both share one citation
     format and one checking function.
"""

from __future__ import annotations

from pathlib import Path

from rag_assistant.generate import (
    GROUNDED_PROMPT,
    PROMPT,
    answer_with_citations,
    build_grounded_prompt,
    build_prompt,
)
from rag_assistant.retriever import Retriever, load_corpus

ROOT = Path(__file__).resolve().parents[1]


class ScriptedAnswerer:
    """A stand-in for a real LLM: returns a fixed answer regardless of the prompt or hits."""

    def __init__(self, text: str) -> None:
        self._text = text

    def answer(self, question: str, hits: list) -> str:
        return self._text


def run() -> None:
    chunks = load_corpus(ROOT / "data" / "corpus")
    retriever = Retriever(chunks)
    question = "why normalise vectors to unit length"
    hits = retriever.search(question, k=3, mode="hybrid")
    real_id = hits[0].chunk.id

    print(f'Question: "{question}"')
    print(f"Retrieved: {[h.chunk.id for h in hits]}\n")

    print("1) Correctly cited answer:")
    honest = answer_with_citations(question, hits, ScriptedAnswerer(f"Cosine similarity needs unit vectors. [{real_id}]"))
    print(f"   text: {honest.text}")
    print(f"   fully_grounded: {honest.fully_grounded}\n")

    print("2) Answer that cites a chunk that was never retrieved:")
    dishonest = answer_with_citations(
        question, hits, ScriptedAnswerer("Cosine similarity needs unit vectors. [made-up-doc.md#99]")
    )
    print(f"   text: {dishonest.text}")
    print(f"   fully_grounded: {dishonest.fully_grounded}")
    print(f"   hallucinated: {[c.chunk_id for c in dishonest.hallucinated]}\n")

    print("3) Loose vs. grounded prompt instructions for the same question/hits:")
    loose = build_prompt(question, hits)
    grounded = build_grounded_prompt(question, hits)
    context_block = "\n\n".join(f"[{h.chunk.id}] {h.chunk.text}" for h in hits)
    print(f"   PROMPT asks the model for: {PROMPT.splitlines()[0]!r}")
    print(f"   GROUNDED_PROMPT asks the model for: {GROUNDED_PROMPT.splitlines()[0]!r} ...")
    print(f"   both share the same context block: {context_block in loose and context_block in grounded}")


if __name__ == "__main__":
    run()
