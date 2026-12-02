"""Answer generation behind a small interface, so the model can be swapped without touching retrieval."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from .retriever import Hit
from .text import tokenize

PROMPT = """Answer the question using only the context below. If the context does not contain the \
answer, say you don't know. Cite sources as [source#index].

Context:
{context}

Question: {question}
Answer:"""

# A stricter variant of PROMPT for when citations matter more than fluency (an audit trail, a
# compliance answer, anything a reader will fact-check sentence by sentence). The weaker PROMPT
# above gets the model to append *a* citation; this one asks for one after *every* sentence that
# makes a claim, and spells out what "grounded" means so the instruction can't be read as
# decorative. Both prompts produce text in the same [source#index] citation format, so
# extract_citations and GroundedAnswer work against either one unchanged - the difference is only
# how hard the prompt pushes for completeness, not the citation syntax itself.
GROUNDED_PROMPT = """Answer the question using only the facts in the context below. Do not use \
outside knowledge and do not guess.

Every sentence in your answer that states a fact must end with a citation marking which context \
chunk it came from, in the form [source#index]. A sentence with no citation will be treated as \
unsupported. If a claim isn't backed by the context, leave it out rather than stating it without \
a citation. If nothing in the context answers the question, reply with exactly: I don't know.

Context:
{context}

Question: {question}
Answer:"""

_CITATION = re.compile(r"\[([^\[\]]+#\d+)\]")


def build_prompt(question: str, hits: list[Hit], template: str = PROMPT) -> str:
    context = "\n\n".join(f"[{h.chunk.id}] {h.chunk.text}" for h in hits)
    return template.format(context=context, question=question)


def build_grounded_prompt(question: str, hits: list[Hit]) -> str:
    """``build_prompt`` with :data:`GROUNDED_PROMPT`'s stricter cite-every-sentence instructions."""
    return build_prompt(question, hits, GROUNDED_PROMPT)


@dataclass(frozen=True)
class Citation:
    """One ``[source#index]`` marker pulled out of a generated answer.

    ``grounded`` is True only when ``chunk_id`` matches a chunk that was actually retrieved and
    handed to the model as context - a citation to anything else is one the model invented (a
    plausible-looking id it made up, or a real chunk id from outside this answer's context), which
    is exactly the failure mode citations are meant to catch.
    """

    chunk_id: str
    grounded: bool

    @property
    def source(self) -> str:
        return self.chunk_id.rsplit("#", 1)[0]


@dataclass(frozen=True)
class CitedAnswer:
    """An answer plus the citations found in it, checked against what was actually retrieved.

    ``fully_grounded`` requires both that every citation found resolves to a retrieved chunk *and*
    that the answer contains at least one citation in the first place - an answer with no
    citations at all is not vacuously grounded, it is unchecked.
    """

    text: str
    citations: list[Citation]
    had_hits: bool

    @property
    def fully_grounded(self) -> bool:
        return self.had_hits and bool(self.citations) and all(c.grounded for c in self.citations)

    @property
    def hallucinated(self) -> list[Citation]:
        return [c for c in self.citations if not c.grounded]


def extract_citations(answer: str, hits: list[Hit]) -> list[Citation]:
    """Pull every ``[source#index]`` marker out of ``answer`` and check it against ``hits``."""
    retrieved_ids = {h.chunk.id for h in hits}
    return [Citation(chunk_id, chunk_id in retrieved_ids) for chunk_id in _CITATION.findall(answer)]


def answer_with_citations(question: str, hits: list[Hit], answerer: Answerer) -> CitedAnswer:
    """Run ``answerer`` and return the answer alongside its citations, checked against ``hits``.

    Works with any ``Answerer`` - ``ExtractiveAnswerer`` already cites inline; an ``LLMAnswerer``
    built with :func:`build_grounded_prompt` (instead of the default, looser ``PROMPT``) is the one
    most likely to come back fully grounded, since that prompt asks for a citation on every
    sentence rather than just one at the end.
    """
    text = answerer.answer(question, hits)
    return CitedAnswer(text, extract_citations(text, hits), had_hits=bool(hits))


class Answerer(Protocol):
    def answer(self, question: str, hits: list[Hit]) -> str: ...


class ExtractiveAnswerer:
    """Offline fallback: return the retrieved sentence that best overlaps the question, with a citation."""

    def answer(self, question: str, hits: list[Hit]) -> str:
        q = set(tokenize(question))
        best: tuple[int, str, str] | None = None
        for h in hits:
            for sentence in h.chunk.text.replace("\n", " ").split(". "):
                overlap = len(q & set(tokenize(sentence)))
                if overlap and (best is None or overlap > best[0]):
                    best = (overlap, sentence.strip().rstrip("."), h.chunk.id)
        if best is None:
            return "I don't know: nothing relevant was retrieved."
        return f"{best[1]}. [{best[2]}]"


class LLMAnswerer:
    """Wraps any ``complete(prompt) -> str`` callable (OpenAI, Anthropic, a local model, a test double)."""

    def __init__(self, complete: Callable[[str], str]) -> None:
        self._complete = complete

    def answer(self, question: str, hits: list[Hit]) -> str:
        if not hits:
            return "I don't know: nothing relevant was retrieved."
        return self._complete(build_prompt(question, hits))
