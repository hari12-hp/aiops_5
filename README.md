# SwiftParcel · Module 4

Python 3.12 was used; the code targets Python 3.10+. Run commands from this folder, after extracting the zip. CPU only. Keep ports 8000, 8002, 5101 and 5102 free.

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD"
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
export RAY_USAGE_STATS_ENABLED=0
python eta_data.py
python -c "import pandas as pd; from eta_data import FEATURES; pd.read_csv('data/eta_fresh.csv')[FEATURES].head(200).to_csv('data/eta_sample.csv', index=False)"
python -m pytest -q
```

`eta_data.py` is the supplied starter, unchanged. It creates the CSVs and both model bundles. Models, databases and virtual environments are intentionally excluded from the submission.

## Reproduce the measurements

Run these one at a time; the load generator shares the machine with each server.

```sh
python measure_http.py
python measure_registry.py
python -m partC.verify_ray > partC/verify_output.txt 2> measurements/ray_runtime.log
```

The first command starts and stops one-worker and two-worker v1 REST servers, runs all five concurrency levels for four seconds each, compares batches 1 and 100, and runs passing and failing smoke probes. It writes `partA/loadtest_results.json` and the smoke evidence in `partD/`. The second registers both models with aliases, records both promotion gates, and starts real `mlflow models serve` processes on ports 5101/5102 for the 200 paired shadow requests. It writes the Part B outputs. Ray verification starts a local cluster with exactly two Ray CPUs and shuts it down when finished. Runtime logs go in `measurements/`.

To run individual services/checks instead:

```sh
# Terminal 1
ETA_MODEL=data/eta_v1.joblib uvicorn partA.eta_app:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
# Terminal 2
python load_test.py --url http://127.0.0.1:8000/v1/models/eta:predict --data data/eta_sample.csv --concurrency 1 2 4 8 16 --duration 4 --out load_raw.json
python partD/smoke_eta.py --url http://127.0.0.1:8000 --expect-version v1 --max-p95-ms 80
# Stop Terminal 1 before using the full measurement scripts.
python -m partB.eta_mlflow register
python -m partB.eta_mlflow gate
mlflow models serve -m models:/eta-model@prod --env-manager local --host 127.0.0.1 --port 5101 --workers 1
# A separate terminal, with the same environment:
mlflow models serve -m models:/eta-model@candidate --env-manager local --host 127.0.0.1 --port 5102 --workers 1
# A third terminal:
python -m partB.eta_mlflow shadow
```

For Ray outside the verification script, `serve run partC.eta_ray:build weight=0.2` builds the application. Its POST body adds `customer_id` to the REST body. The verification script is the reproducible two-CPU configuration.

The only additions to the starter `load_test.py` are mean request latency, elapsed wall time, and achieved RPS including the final in-flight request drain. Its original RPS field remains available. The report uses achieved RPS. Metrics on a multi-worker REST service are per process; a real deployment should scrape each worker separately or configure Prometheus multiprocess collection. The report's load and latency numbers come from the client.

See `REPORT.md` for results, reasoning, abort criteria and test limits. `REPORT.pdf` is the same report in a compact monochrome layout. Submission filename: `Module4_da24b005.zip`. For the exact versions used, install `requirements.lock` instead of `requirements.txt`.
