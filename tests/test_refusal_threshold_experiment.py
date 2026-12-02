import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "refusal_threshold_experiment",
    Path(__file__).resolve().parents[1] / "scripts" / "refusal_threshold_experiment.py",
)
assert SPEC is not None and SPEC.loader is not None
experiment = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(experiment)


def test_run_reports_a_threshold_that_never_refuses_a_genuine_question(capsys):
    result = experiment.run()
    assert result["threshold"] < result["worst_in_corpus"]
    out = capsys.readouterr().out
    assert "0/50 genuine questions wrongly refused" in out


def test_the_threshold_still_catches_most_out_of_corpus_questions():
    result = experiment.run()
    assert result["out_of_corpus_caught"] >= len(experiment.OUT_OF_CORPUS_QUESTIONS) // 2
