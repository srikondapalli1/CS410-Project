# Shortcuts. Each target is just the command shown, so you can also run them by hand.
.PHONY: install install-app data pipeline eval app demo test

install-app: # enough to open the app with the included results
	pip install -r requirements-app.txt

install:     # everything (pipeline + tests)
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -r requirements.txt

data:        # re-download the headphone slice (streams ~8 GB, keeps ~1 MB)
	python scripts/download_data.py

pipeline:    # clauses -> embeddings -> clusters -> sentiment -> artifacts/
	python scripts/run_pipeline.py

eval:        # compare semantic vs keyword on data/eval_labels.csv
	python scripts/run_eval.py

app:
	streamlit run app.py

demo:
	python scripts/demo.py

test:
	python -m pytest -q
