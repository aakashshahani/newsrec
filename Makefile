# Reproducible pipeline. On Windows without `make`, just run the `python ...` line from
# each target directly (see README quickstart).

.PHONY: install install-serve data features baselines two-tower sasrec ab latency \
        eval-all test api dashboard docker-up clean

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

two-tower:          ## train two-tower + build FAISS index + eval
	python scripts/train_two_tower.py

sasrec:             ## train sequential model + eval
	python scripts/train_sasrec.py

ab:                 ## A/B simulation
	python scripts/run_ab_test.py

latency:            ## serving latency benchmark
	python scripts/benchmark_latency.py

eval-all: baselines two-tower sasrec ab latency   ## everything end to end

test:
	python -m pytest -q

api:                ## serve the API
	uvicorn newsrec.serving.api:app --app-dir src --port 8000

dashboard:          ## serve the Streamlit dashboard
	streamlit run src/newsrec/dashboard/app.py

docker-up:
	docker compose up --build

clean:
	rm -rf artifacts/*.npz artifacts/*.faiss artifacts/*.pt artifacts/*.json
