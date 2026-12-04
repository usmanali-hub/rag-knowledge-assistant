"""Faithfulness: does a cited sentence's claim actually match what its cited chunk says?

Day 44's citation checking (``generate.extract_citations``) only checks that a ``[source#index]``
marker resolves to a chunk that was genuinely retrieved - it can't tell a faithful citation from an
unfaithful one, because a citation can point at a real, retrieved chunk and still misrepresent
what that chunk actually says ("citing" something is not the same as being supported by it). This
module checks the content, not just the pointer: for each cited sentence in an answer, how much of
that sentence's own vocabulary actually appears in the chunk it cites.

The real version of this check is normally an NLI/entailment model (does the chunk entail the
sentence); this is a lexical stand-in, following the same "name and document the substitute, don't
pass it off as the real thing" approach as ``rerank.OverlapReranker`` - this sandbox has no model
access for a trained entailment classifier either. Lexical overlap is a cruder test (it can't catch
a sentence that states the cited chunk's exact opposite using the same words, for instance), but it
does catch the failure mode this project can actually produce test cases for: a sentence that
asserts something its citation's chunk never mentions at all.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .retriever import Hit
from .text import tokenize

_CITATION = re.compile(r"\[([^\[\]]+#\d+)\]")
# A "unit" is a run of text up to its period, plus any citation marker(s) immediately following -
# which may trail right after the period with no space before the next sentence starts ("Claim
# one. [id1] Claim two. [id2]"), so a plain split on ". " would otherwise attach "[id1]" to the
# front of "Claim two" instead of the back of "Claim one".
_UNIT = re.compile(r"(.+?\.)\s*((?:\[[^\[\]]+#\d+\]\s*)*)")


def sentence_faithfulness(sentence: str, source_text: str) -> float:
    """Fraction of ``sentence``'s own distinct words that also appear in ``source_text``.

    A sentence with no content words at all (after stopword removal - "yes." or "I don't know")
    is treated as vacuously faithful (1.0): it asserts nothing checkable, so there is nothing to
    be unfaithful *about*.
    """
    claim_tokens = set(tokenize(sentence))
    if not claim_tokens:
        return 1.0
    source_tokens = set(tokenize(source_text))
    return len(claim_tokens & source_tokens) / len(claim_tokens)


@dataclass(frozen=True)
class FaithfulnessReport:
    mean_score: float
    checked: int
    unchecked: int
    per_sentence: list[tuple[str, float]]
    min_score: float

    @property
    def fully_faithful(self) -> bool:
        """True only when every checkable sentence clears ``min_score``. Like
        ``CitedAnswer.fully_grounded``, an answer with nothing checkable isn't vacuously
        faithful - it's simply outside what this metric can speak to.
        """
        return self.checked > 0 and all(score >= self.min_score for _, score in self.per_sentence)


def answer_faithfulness(answer_text: str, hits: list[Hit], min_score: float = 0.5) -> FaithfulnessReport:
    """Split ``answer_text`` into sentences, and for each one that carries a ``[source#index]``
    citation, score how much of that sentence's vocabulary is actually present in the cited
    chunk's text. ``hits`` supplies the chunk text each citation id points to - a citation to an
    id that isn't in ``hits`` at all is left unchecked here, the same failure
    ``generate.extract_citations`` already flags as hallucinated, not re-flagged by this metric.
    A sentence with no citation at all is also left unchecked, not scored as unfaithful - this
    metric only judges sentences that make a checkable claim in the first place.
    """
    chunk_by_id = {h.chunk.id: h.chunk.text for h in hits}
    per_sentence: list[tuple[str, float]] = []
    unchecked = 0

    cleaned = answer_text.replace("\n", " ").strip()
    units = [m.group(0) for m in _UNIT.finditer(cleaned)] if cleaned else []
    if not units and cleaned:
        units = [cleaned]  # no period anywhere; treat the whole answer as one unit

    for unit in units:
        unit = unit.strip()
        if not unit:
            continue
        citation_ids = _CITATION.findall(unit)
        claim = _CITATION.sub("", unit).strip().rstrip(".")
        resolvable = [cid for cid in citation_ids if cid in chunk_by_id]
        if not resolvable:
            unchecked += 1
            continue
        source_text = " ".join(chunk_by_id[cid] for cid in resolvable)
        per_sentence.append((claim, sentence_faithfulness(claim, source_text)))

    mean_score = sum(score for _, score in per_sentence) / len(per_sentence) if per_sentence else 0.0
    return FaithfulnessReport(mean_score, len(per_sentence), unchecked, per_sentence, min_score)
