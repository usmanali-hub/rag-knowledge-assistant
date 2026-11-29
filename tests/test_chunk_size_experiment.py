import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "chunk_size_experiment",
    Path(__file__).resolve().parents[1] / "scripts" / "chunk_size_experiment.py",
)
assert SPEC is not None and SPEC.loader is not None
experiment = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(experiment)


def test_run_reports_one_row_per_setting_with_more_chunks_at_smaller_sizes():
    settings = [(20, 5), (80, 20)]
    rows = experiment.run(settings, k=3)
    assert [(r["size"], r["overlap"]) for r in rows] == settings
    # a smaller chunk window over the same corpus produces more, not fewer, chunks
    assert rows[0]["num_chunks"] > rows[1]["num_chunks"]


def test_run_reports_metrics_in_the_valid_recall_and_mrr_range():
    rows = experiment.run([(80, 20)], k=3)
    row = rows[0]
    assert 0.0 <= row["recall@3"] <= 1.0
    assert 0.0 <= row["mrr"] <= 1.0


def test_format_table_has_one_row_per_result_plus_header_and_separator():
    rows = experiment.run([(40, 10), (80, 20)], k=3)
    table = experiment.format_table(rows)
    lines = table.splitlines()
    assert lines[0].startswith("| size | overlap |")
    assert len(lines) == 2 + len(rows)
