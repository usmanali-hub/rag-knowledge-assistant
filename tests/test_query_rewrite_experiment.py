import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "query_rewrite_experiment",
    Path(__file__).resolve().parents[1] / "scripts" / "query_rewrite_experiment.py",
)
assert SPEC is not None and SPEC.loader is not None
experiment = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(experiment)


def test_run_reports_all_three_groups(capsys):
    results = experiment.run()
    assert set(results) == {"abbreviation", "decomposition", "plain"}
    for scores in results.values():
        assert "plain" in scores and "rewritten" in scores
        assert "recall@3" in scores["plain"] and "mrr" in scores["plain"]
    out = capsys.readouterr().out
    assert "abbreviation (10 questions)" in out
    assert "decomposition (10 questions)" in out
    assert "plain (10 questions)" in out


def test_golden_questions_file_has_ten_of_each_type():
    import json

    cases = json.loads((experiment.ROOT / "evals" / "golden_questions.json").read_text())
    assert len(cases) == 30
    by_type: dict[str, int] = {}
    for case in cases:
        by_type[case["type"]] = by_type.get(case["type"], 0) + 1
    assert by_type == {"abbreviation": 10, "decomposition": 10, "plain": 10}
