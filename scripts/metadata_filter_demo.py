"""Demonstrates metadata filtering: the same query, searched with and without restricting results
to one category of document.

Every corpus document is tagged by `load_corpus` with a `category` (retrieval/llm/infra, from
`rag_assistant.categories`) and a `source_type` (file extension). This script picks a query that
genuinely has relevant passages in more than one category, to show a real case where filtering
changes which chunks come back - not just a filter that happens to match everything anyway.
"""

from __future__ import annotations

from pathlib import Path

from rag_assistant.retriever import Retriever, load_corpus

ROOT = Path(__file__).resolve().parents[1]


def run() -> None:
    chunks = load_corpus(ROOT / "data" / "corpus")
    retriever = Retriever(chunks)

    # "caching" has a real passage in infra (an HTTP/application cache) and in llm (prompt
    # caching) - a query generic enough to match both is exactly the case metadata filtering is
    # for: narrowing down which sense of "caching" the reader actually wants.
    query = "how does caching reduce cost"

    print(f'Query: "{query}"\n')

    unfiltered = retriever.search(query, k=5, mode="bm25")
    print("Unfiltered (top 5):")
    for hit in unfiltered:
        print(f"  {hit.chunk.id:30s} category={hit.chunk.metadata.get('category')}")

    print("\nFiltered to category=infra:")
    for hit in retriever.search(
        query, k=5, mode="bm25", metadata_filter={"category": "infra"}
    ):
        print(f"  {hit.chunk.id:30s} category={hit.chunk.metadata.get('category')}")

    print("\nFiltered to category=llm:")
    for hit in retriever.search(
        query, k=5, mode="bm25", metadata_filter={"category": "llm"}
    ):
        print(f"  {hit.chunk.id:30s} category={hit.chunk.metadata.get('category')}")


if __name__ == "__main__":
    run()
