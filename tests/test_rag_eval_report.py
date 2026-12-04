import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "rag_eval_report",
    Path(__file__).resolve().parents[1] / "scripts" / "rag_eval_report.py",
)
assert SPEC is not None and SPEC.loader is not None
report = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(report)


def test_run_prints_hit_rate_for_every_mode_and_k(capsys):
    report.run()
    out = capsys.readouterr().out
    assert "Retrieval hit rate" in out
    for mode in ("bm25", "dense", "hybrid"):
        assert mode in out
    for k in report.KS:
        assert f"hit@{k}" in out


def test_run_shows_a_faithful_and_a_hallucinating_score_for_contrast(capsys):
    report.run()
    out = capsys.readouterr().out
    assert "ExtractiveAnswerer faithfulness" in out
    assert "scripted hallucinating answer" in out


def test_extractive_answerer_is_genuinely_fully_faithful_on_the_real_eval_set():
    # Guards the report's own premise: a sanity check that the metric behaves sensibly on an
    # answerer that, by construction, can only ever copy retrieved text verbatim.
    from rag_assistant.cli import make_embedder
    from rag_assistant.evaluate import load_cases
    from rag_assistant.faithfulness import answer_faithfulness
    from rag_assistant.generate import ExtractiveAnswerer
    from rag_assistant.retriever import Retriever, load_corpus

    chunks = load_corpus(report.ROOT / "data" / "corpus")
    retriever = Retriever(chunks, make_embedder("lsa", chunks))
    cases = load_cases(report.ROOT / "evals" / "questions.json")
    answerer = ExtractiveAnswerer()

    scores = []
    for case in cases:
        hits = retriever.search(case["question"], k=3, mode="hybrid")
        answer_text = answerer.answer(case["question"], hits)
        scores.append(answer_faithfulness(answer_text, hits).mean_score)
    assert sum(scores) / len(scores) == 1.0
