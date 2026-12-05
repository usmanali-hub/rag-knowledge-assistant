"""Smoke tests for the Streamlit UI.

There's no way to click through a live browser UI from this sandbox, so these use Streamlit's own
``AppTest`` harness (runs the script headlessly and inspects the resulting widget tree) plus direct
calls to :func:`rag_assistant.app.run_pipeline`, which is the part that actually does retrieval and
answering and is worth testing independently of any Streamlit machinery.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from rag_assistant.app import run_pipeline
from rag_assistant.cache import CachedAnswerer
from rag_assistant.cli import ROOT, make_embedder
from rag_assistant.generate import ExtractiveAnswerer
from rag_assistant.history import Turn
from rag_assistant.retriever import Retriever, load_corpus

APP_PATH = str(Path(__file__).resolve().parents[1] / "src" / "rag_assistant" / "app.py")


def _retriever() -> Retriever:
    chunks = load_corpus(ROOT / "data" / "corpus")
    return Retriever(chunks, make_embedder("lsa", chunks))


def test_app_loads_without_raising():
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception


def test_app_title_is_rendered():
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert any("RAG knowledge assistant" in t.value for t in at.title)


def _ask_button(at: AppTest):
    return next(b for b in at.button if b.label == "Ask")


def test_asking_a_question_shows_an_answer_and_no_exception():
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    at.text_input[0].set_value("Why normalise vectors to unit length?")
    _ask_button(at).click().run()
    assert not at.exception
    assert any("Answer" in m.value for m in at.markdown)


def test_asking_the_same_question_twice_reports_a_cache_hit():
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    at.text_input[0].set_value("Why normalise vectors to unit length?")
    _ask_button(at).click().run()
    _ask_button(at).click().run()
    assert not at.exception
    assert any("Served from cache" in c.value for c in at.caption)


def test_run_pipeline_returns_hits_and_a_grounded_citation_for_an_in_corpus_question():
    retriever = _retriever()
    hits, cited, retrieval_question = run_pipeline(
        retriever, "Why normalise vectors to unit length?", "hybrid", 3, "top-k", 10, 0.5
    )
    assert hits
    assert cited.fully_grounded
    assert retrieval_question == "Why normalise vectors to unit length?"


def test_run_pipeline_refuses_an_out_of_corpus_question():
    retriever = _retriever()
    _hits, cited, _query = run_pipeline(
        retriever, "What is the tallest mountain in South America", "hybrid", 3, "top-k", 10, 0.5
    )
    assert "I don't know" in cited.text


def test_run_pipeline_rerank_strategy_matches_cli_dispatch():
    retriever = _retriever()
    hits, _cited, _query = run_pipeline(
        retriever, "Why normalise vectors to unit length?", "hybrid", 3, "rerank", 10, 0.5
    )
    assert len(hits) <= 3


def test_run_pipeline_diverse_strategy_runs_without_error():
    retriever = _retriever()
    hits, _cited, _query = run_pipeline(
        retriever, "Why normalise vectors to unit length?", "hybrid", 3, "diverse (MMR)", 10, 0.5
    )
    assert len(hits) <= 3


def test_run_pipeline_rewrite_strategy_runs_without_error():
    retriever = _retriever()
    hits, _cited, _query = run_pipeline(
        retriever, "Why normalise vectors to unit length?", "hybrid", 3, "rewrite", 10, 0.5
    )
    assert len(hits) <= 3


def test_run_pipeline_uses_the_given_answerer_and_reports_cache_hits():
    retriever = _retriever()
    answerer = CachedAnswerer(ExtractiveAnswerer())
    question = "Why normalise vectors to unit length?"
    run_pipeline(retriever, question, "hybrid", 3, "top-k", 10, 0.5, answerer)
    assert answerer.stats.hits == 0 and answerer.stats.misses == 1
    run_pipeline(retriever, question, "hybrid", 3, "top-k", 10, 0.5, answerer)
    assert answerer.stats.hits == 1 and answerer.stats.misses == 1


def test_run_pipeline_expands_a_followup_question_using_history():
    retriever = _retriever()
    history = [Turn("Why normalise vectors to unit length?", "...")]
    _hits, _cited, retrieval_question = run_pipeline(
        retriever, "What about that?", "hybrid", 3, "top-k", 10, 0.5, ExtractiveAnswerer(), history
    )
    assert "normalise" in retrieval_question
