"""Stable customer buckets with separately scalable ETA deployments."""
import hashlib
import math
from pathlib import Path
import time
from typing import Annotated
from uuid import uuid4

from fastapi import FastAPI, Header
from pydantic import Field
import joblib
import pandas as pd
from ray import serve

from eta_schema import PredictRequest


def bucket(customer_id):
    return int.from_bytes(hashlib.sha256(customer_id.encode("utf-8")).digest()[:8], "big")


def candidate_customer(customer_id, weight):
    return bucket(customer_id) < int(weight * (1 << 64))


class CanaryRequest(PredictRequest):
    customer_id: Annotated[str, Field(min_length=1, max_length=256)]


@serve.deployment(ray_actor_options={"num_cpus": .25}, max_ongoing_requests=16)
class EtaModel:
    def __init__(self, bundle_path, extra_work_ms=0.0):
        bundle = joblib.load(bundle_path)
        self.model = bundle["model"]
        self.columns = list(bundle["feature_columns"])
        self.version = str(bundle["version"])
        self.extra_work_ms = extra_work_ms

    def predict(self, rows):
        if self.extra_work_ms:
            time.sleep(self.extra_work_ms / 1000)
        predictions = self.model.predict(pd.DataFrame(rows, columns=self.columns))
        return {"predictions": [round(float(p), 1) for p in predictions],
                "model_version": self.version}


api = FastAPI(title="SwiftParcel sticky canary")


@serve.deployment(ray_actor_options={"num_cpus": .1}, num_replicas=1, max_ongoing_requests=64)
@serve.ingress(api)
class EtaRouter:
    def __init__(self, prod, candidate, weight):
        self.prod = prod
        self.candidate = candidate
        self.weight = weight

    @api.post("/v1/models/eta:predict")
    async def predict(self, body: CanaryRequest, x_beta: str | None = Header(default=None),
                      x_request_id: str | None = Header(default=None)):
        candidate = x_beta == "1" or candidate_customer(body.customer_id, self.weight)
        handle = self.candidate if candidate else self.prod
        rows = [row.model_dump() for row in body.instances]
        result = await handle.predict.remote(rows)
        return {**result, "arm": "v2" if candidate else "v1",
                "request_id": x_request_id if x_request_id is not None else str(uuid4())}


def build(weight=0.1, extra_work_ms=0.0):
    weight, extra_work_ms = float(weight), float(extra_work_ms)
    if not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("weight must be in [0, 1]")
    if not math.isfinite(extra_work_ms) or extra_work_ms < 0:
        raise ValueError("extra_work_ms must be finite and non-negative")
    prod = EtaModel.options(name="eta-prod", num_replicas=2).bind(
        str(Path("data/eta_v1.joblib").resolve()))
    candidate = EtaModel.options(name="eta-candidate", autoscaling_config={
        "min_replicas": 1, "max_replicas": 3, "target_ongoing_requests": 4,
        "metrics_interval_s": 2, "look_back_period_s": 10,
        "upscale_delay_s": 5, "downscale_delay_s": 30,
    }).bind(str(Path("data/eta_v2.joblib").resolve()), extra_work_ms)
    return EtaRouter.bind(prod, candidate, weight)
