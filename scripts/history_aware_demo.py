"""Demonstrates history-aware retrieval: a follow-up question retrieved literally versus retrieved
after :func:`rag_assistant.history.contextualize_query` expands it with the prior question's words.

Picks a follow-up that's realistic in a conversation but nearly empty as a standalone query, asks
the retriever both ways, and shows whether the expanded version actually finds the chunk the
conversation is really about.
"""

from __future__ import annotations

from pathlib import Path

from rag_assistant.cli import make_embedder
from rag_assistant.history import Turn, contextualize_query
from rag_assistant.retriever import Retriever, load_corpus

ROOT = Path(__file__).resolve().parents[1]


def run() -> None:
    chunks = load_corpus(ROOT / "data" / "corpus")
    retriever = Retriever(chunks, make_embedder("lsa", chunks))

    first_question = "What is BM25?"
    followup = "What about that?"
    history = [Turn(first_question, "...")]

    print(f'Turn 1: "{first_question}"')
    print(f'Turn 2 (as typed): "{followup}"')
    expanded = contextualize_query(followup, history)
    print(f'Turn 2 (contextualized): "{expanded}"\n')

    literal_hits = retriever.search(followup, k=3, mode="hybrid")
    expanded_hits = retriever.search(expanded, k=3, mode="hybrid")

    print("Retrieved from the literal follow-up:")
    for hit in literal_hits:
        print(f"  {hit.score:7.3f}  {hit.chunk.id}")

    print("\nRetrieved from the contextualized follow-up:")
    for hit in expanded_hits:
        print(f"  {hit.score:7.3f}  {hit.chunk.id}")

    changed = [h.chunk.id for h in literal_hits] != [h.chunk.id for h in expanded_hits]
    print(f"\nretrieval changed: {changed}")


if __name__ == "__main__":
    run()
