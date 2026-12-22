# Reproducible pipeline. On Windows without `make`, just run the `python ...` line from
# each target directly (see README quickstart).

.PHONY: install install-serve data features baselines two-tower sasrec hybrid reranker seed-study \
        ablation ab latency eval-all site figures test lint api dashboard docker-up clean

install:            ## full env (training + serving)
	pip install -r requirements.txt

install-serve:      ## serving-only env (no torch)
	pip install -r requirements-serve.txt

data:               ## download MINDsmall and parse to Parquet
	python scripts/download_data.py
	python scripts/run_eda.py

features:           ## build content embeddings
	python scripts/build_features.py

baselines:          ## popularity / SVD / ALS + eval
	python scripts/train_baselines.py

two-tower: features ## train two-tower + build FAISS index + eval
	python scripts/train_two_tower.py

sasrec: features    ## train sequential model + eval
	python scripts/train_sasrec.py

seed-study: features ## training length on a validation day, then five seeds (GPU, about 75 min)
	python scripts/seed_study.py --device cuda

hybrid: baselines two-tower sasrec   ## tune the blend on 10% of dev users, score the rest
	python scripts/eval_hybrid.py

reranker: two-tower ## LightGBM re-ranker over two-tower candidates + eval
	python scripts/train_reranker.py

ablation: two-tower ## re-ranker feature variants (leaky, frozen, live, score only)
	python scripts/reranker_ablation.py

ab: two-tower       ## A/B simulation (offline replay)
	python scripts/run_ab_test.py

latency: two-tower  ## serving latency benchmark
	python scripts/benchmark_latency.py

eval-all: baselines two-tower sasrec hybrid reranker ablation ab latency   ## everything end to end

site:               ## export the static demo's data from the artifacts
	python scripts/export_site_data.py

figures:            ## README charts from the saved results
	python scripts/make_figures.py

test:
	python -m pytest -q

lint:
	ruff check src scripts tests

api:                ## serve the API
	uvicorn newsrec.serving.api:app --app-dir src --port 8000

dashboard:          ## serve the Streamlit dashboard
	streamlit run src/newsrec/dashboard/app.py

docker-up:
	docker compose up --build

clean:              ## remove trained models and indexes (keeps the results JSON, slow to redo)
	rm -f artifacts/*.npz artifacts/*.faiss artifacts/*.pt artifacts/reranker.txt
