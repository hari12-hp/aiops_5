"""Bundle registration, offline release gate, and paired shadow measurements."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import time

import joblib
import mlflow
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
import requests
from sklearn.metrics import mean_absolute_error

from eta_data import FEATURES, make_data

NAME = "eta-model"


class EtaPyfunc(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        bundle = joblib.load(context.artifacts["bundle"])
        self.model = bundle["model"]
        self.columns = list(bundle["feature_columns"])
        self.version = str(bundle["version"])

    def predict(self, context, model_input, params=None):
        frame = pd.DataFrame(model_input)[self.columns]
        values = self.model.predict(frame)
        return pd.DataFrame({"eta_minutes": np.round(values, 1),
                             "model_version": [self.version] * len(frame)})


def configure():
    uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    return MlflowClient()


def register():
    client = configure()
    experiment_name = "swiftparcel-eta"
    if client.get_experiment_by_name(experiment_name) is None:
        client.create_experiment(experiment_name,
                                 artifact_location=Path("mlartifacts").resolve().as_uri())
    mlflow.set_experiment(experiment_name)
    example = make_data(5, seed=11)[FEATURES]
    requirements = [f"{package}=={version(package)}" for package in
                    ("mlflow", "cloudpickle", "numpy", "pandas", "scikit-learn", "joblib", "SQLAlchemy", "scipy")]
    table = []
    for alias, label in [("prod", "v1"), ("candidate", "v2")]:
        path = Path(f"data/eta_{label}.joblib").resolve()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        existing = [v for v in client.search_model_versions(f"name='{NAME}'")
                    if v.tags.get("bundle_sha256") == digest]
        if existing:
            registered = max(existing, key=lambda v: int(v.version))
        else:
            bundle = joblib.load(path)
            output = pd.DataFrame({"eta_minutes": np.round(bundle["model"].predict(example), 1),
                                   "model_version": [str(bundle["version"])] * len(example)})
            with mlflow.start_run(run_name=f"eta-{label}"):
                logged = mlflow.pyfunc.log_model(
                    artifact_path="eta", python_model=EtaPyfunc(),
                    code_paths=["partB", "eta_data.py"],
                    artifacts={"bundle": str(path)}, signature=infer_signature(example, output),
                    input_example=example, pip_requirements=requirements)
                registered = mlflow.register_model(logged.model_uri, NAME)
            client.set_model_version_tag(NAME, registered.version, "bundle_sha256", digest)
            client.set_model_version_tag(NAME, registered.version, "bundle_version", label)
        client.set_registered_model_alias(NAME, alias, registered.version)
        table.append({"version": str(registered.version), "alias": alias, "bundle": label})
    return table


def decide(prod, cand, min_rel_gain=0.03, max_p95_ms=10.0, max_slice_regression=0.05):
    """All four inclusive criteria must pass; invalid measurements fail closed."""
    thresholds = (min_rel_gain, max_p95_ms, max_slice_regression)
    if (not all(math.isfinite(float(x)) for x in thresholds)
            or not 0 <= min_rel_gain <= 1 or max_p95_ms < 0 or max_slice_regression < 0):
        raise ValueError("Invalid release thresholds")
    keys = ("mae", "mae_rush", "mae_rain", "p95_ms")
    try:
        valid = all(math.isfinite(float(metrics[k])) and float(metrics[k]) >= 0
                    for metrics in (prod, cand) for k in keys)
    except (KeyError, TypeError, ValueError, OverflowError):
        valid = False
    if not valid:
        return {"criteria": dict(overall_mae=False, p95_latency=False,
                                 rush_slice=False, rain_slice=False), "promote": False}
    # Multiplication avoids dividing by zero for an already-perfect production model.
    criteria = {
        "overall_mae": bool(cand["mae"] <= prod["mae"] * (1 - min_rel_gain)),
        "p95_latency": bool(cand["p95_ms"] <= max_p95_ms),
        "rush_slice": bool(cand["mae_rush"] <= prod["mae_rush"] * (1 + max_slice_regression)),
        "rain_slice": bool(cand["mae_rain"] <= prod["mae_rain"] * (1 + max_slice_regression)),
    }
    return {"criteria": criteria, "promote": all(criteria.values())}


def evaluate(model, fresh):
    frame = fresh[FEATURES]
    truth = fresh["eta_minutes"].to_numpy()
    values = model.predict(frame)["eta_minutes"].to_numpy()
    rush = frame.hour.isin([7, 8, 9, 16, 17, 18, 19]).to_numpy()
    rain = frame.rain.eq(1).to_numpy()
    # Warm up outside the 200 measured, single-row predictions.
    model.predict(frame.iloc[:1])
    samples = []
    for i in range(200):
        row = frame.iloc[i:i + 1]
        start = time.perf_counter()
        model.predict(row)
        samples.append((time.perf_counter() - start) * 1000)
    return {"mae": float(mean_absolute_error(truth, values)),
            "mae_rush": float(mean_absolute_error(truth[rush], values[rush])),
            "mae_rain": float(mean_absolute_error(truth[rain], values[rain])),
            "p95_ms": float(np.percentile(samples, 95))}


def promotion_gate(**thresholds):
    configure()
    fresh = make_data(2000, seed=99)
    prod = evaluate(mlflow.pyfunc.load_model(f"models:/{NAME}@prod"), fresh)
    cand = evaluate(mlflow.pyfunc.load_model(f"models:/{NAME}@candidate"), fresh)
    return {"prod": prod, "candidate": cand, "thresholds": thresholds,
            **decide(prod, cand, **thresholds)}


def shadow(prod_url="http://127.0.0.1:5101", cand_url="http://127.0.0.1:5102"):
    rows = pd.read_csv("data/eta_fresh.csv")[FEATURES].head(200).to_dict("records")
    sessions = [requests.Session(), requests.Session()]
    values, times, versions = [[], []], [[], []], [set(), set()]

    def one(arm, row):
        start = time.perf_counter()
        response = sessions[arm].post([prod_url, cand_url][arm] + "/invocations",
                                      json={"dataframe_records": [row]}, timeout=30)
        elapsed = (time.perf_counter() - start) * 1000
        response.raise_for_status()
        prediction = response.json()["predictions"][0]
        return float(prediction["eta_minutes"]), elapsed, prediction["model_version"]

    try:
        for arm in (0, 1):
            one(arm, rows[0])
        with ThreadPoolExecutor(max_workers=2) as pool:
            for row in rows:
                futures = [pool.submit(one, arm, row) for arm in (0, 1)]
                for arm, future in enumerate(futures):
                    prediction, elapsed, model_version = future.result()
                    values[arm].append(prediction)
                    times[arm].append(elapsed)
                    versions[arm].add(model_version)
    finally:
        for session in sessions:
            session.close()
    difference = np.abs(np.array(values[0]) - np.array(values[1]))
    return {"paired_requests": len(rows),
            "mean_absolute_difference_minutes": float(difference.mean()),
            "percent_difference_over_10_minutes": float(np.mean(difference > 10) * 100),
            "prod_p95_ms": float(np.percentile(times[0], 95)),
            "candidate_p95_ms": float(np.percentile(times[1], 95)),
            "versions": [sorted(v) for v in versions],
            "prod_latency_ms": times[0], "candidate_latency_ms": times[1],
            "absolute_differences_minutes": difference.tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["register", "gate", "shadow"])
    args = parser.parse_args()
    if args.command == "register":
        result = register()
    elif args.command == "gate":
        result = {"default": promotion_gate(), "strict_60_percent": promotion_gate(min_rel_gain=.60)}
    else:
        result = shadow()
    print(json.dumps(result, indent=2))
