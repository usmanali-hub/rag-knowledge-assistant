"""History-aware retrieval: folding recent conversation turns into a follow-up question before it's
retrieved, so a question like "how does it handle that?" doesn't get searched literally.

A retriever matches words in the query against words in the corpus. A follow-up question that
leans on conversational context - a pronoun ("it", "that", "those"), an implicit subject ("what
about latency?"), or just a short fragment - carries little of its own vocabulary to match against,
so it retrieves badly on its own even though a person following the conversation would know exactly
what it means.

This is a lexical stand-in for what a real multi-turn RAG system does with an LLM call ("rewrite
this follow-up as a standalone question, given the conversation so far") - there's no model here to
ask, so instead: when a question looks like a follow-up (starts with a pronoun/reference word, or is
short and shares little vocabulary with the corpus-relevant terms it would need), splice in the
content words from the most recent prior question. This is the same category of substitute as
``rerank.OverlapReranker`` for a cross-encoder and ``faithfulness.sentence_faithfulness`` for an
entailment model: named plainly as an approximation, not passed off as real coreference resolution.
It will miss cases a real model would catch (a follow-up that references something several turns
back, or rephrases rather than referring) and can misfire on a short *new* question that happens to
start with one of the trigger words - both are inherent to a word-pattern heuristic, not bugs to
chase out.
"""

from __future__ import annotations

from dataclasses import dataclass

_REFERENCE_STARTERS = frozenset(
    {
        "it",
        "it's",
        "its",
        "that",
        "those",
        "this",
        "these",
        "they",
        "them",
        "there",
        "and",
        "but",
        "so",
    }
)

SHORT_QUESTION_WORDS = 4


@dataclass(frozen=True)
class Turn:
    """One exchange: the question asked and the answer given."""

    question: str
    answer: str


def looks_like_followup(question: str, max_words: int = SHORT_QUESTION_WORDS) -> bool:
    """True if ``question`` leans on prior context rather than standing alone.

    Two independent signals, either is enough: it opens with a reference/connective word (a
    pronoun, demonstrative, or conjunction - "it", "that", "and", ...), or it's short enough
    (``max_words`` words or fewer) that it's unlikely to carry its own retrievable vocabulary.

    Deliberately excludes question words ("what", "how", "why", ...) from the reference-word list:
    those open plenty of perfectly standalone questions ("Why normalise vectors to unit length?"),
    so treating them as a follow-up signal would misfire constantly. A short question word combo
    like "what about latency?" is still caught by the length check instead.
    """
    words = question.strip().split()
    if not words:
        return False
    if words[0].strip(",.?!").lower() in _REFERENCE_STARTERS:
        return True
    return len(words) <= max_words


def contextualize_query(question: str, history: list[Turn], max_turns: int = 1) -> str:
    """Expand ``question`` with content words from the last ``max_turns`` prior questions, if it
    looks like a follow-up; otherwise return it unchanged.

    Prior *questions* are used, not answers: an answer can be long and pull in corpus vocabulary
    unrelated to what's actually being asked next, while the previous question is a tighter signal
    of what topic a pronoun or short follow-up is likely pointing back at.
    """
    if not history or not looks_like_followup(question):
        return question
    prior_questions = " ".join(turn.question for turn in history[-max_turns:])
    return f"{question} {prior_questions}".strip()
