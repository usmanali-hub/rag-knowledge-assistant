# From a fresh clone to a checked, evaluated and timed retrieval pipeline:  make demo
PY ?= python

.PHONY: install demo test
install:
	$(PY) -m pip install -e ".[dev]"

demo:
	$(PY) -m rag_assistant ask "Why normalise vectors to unit length?"
	$(PY) -m rag_assistant eval
	$(PY) scripts/latency_benchmark.py --repeats 3
	$(PY) scripts/chunk_size_experiment.py
	$(PY) scripts/vector_store_benchmark.py || echo "(skipped: install the vectorstores extra for this step)"
	$(PY) scripts/metadata_filter_demo.py
	$(PY) scripts/grounded_prompt_demo.py
	$(PY) scripts/refusal_threshold_experiment.py
	$(PY) scripts/reranking_demo.py
	$(PY) scripts/mmr_diversity_demo.py
	$(PY) scripts/query_rewrite_experiment.py
	$(PY) scripts/rag_eval_report.py
	$(PY) scripts/pipeline_latency_profile.py --repeats 3
	$(PY) scripts/cost_control_demo.py
	$(PY) scripts/history_aware_demo.py

test:
	$(PY) -m pytest -q
