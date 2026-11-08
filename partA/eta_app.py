"""Small batch ETA service. Start from the repository root with uvicorn."""
import json
import logging
import math
import os
import time
from uuid import uuid4

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest
from eta_schema import PredictRequest
from starlette.exceptions import HTTPException

logger = logging.getLogger(__name__)
FEATURES = ["distance_km", "n_stops", "hour", "weekday", "traffic_index", "rain", "weight_kg"]




bundle = joblib.load(os.environ.get("ETA_MODEL", "data/eta_v1.joblib"))
model = bundle["model"]
feature_columns = list(bundle["feature_columns"])
model_version = str(bundle["version"])
app = FastAPI(title="SwiftParcel ETA", version="1.0")
registry = CollectorRegistry()
requests_total = Counter("eta_requests_total", "Completed HTTP requests", ["path", "status"], registry=registry)
latency = Histogram("eta_request_latency_seconds", "HTTP request latency", ["path"],
                    buckets=(.001, .005, .01, .025, .05, .08, .1, .25, .5, 1, 5), registry=registry)


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID")
    if request_id is None:
        request_id = str(uuid4())
    request.state.request_id = request_id
    start = time.perf_counter()
    try:
        response = await call_next(request)
        # All JSON responses, including framework errors, carry the same ID.
        if response.headers.get("content-type", "").startswith("application/json"):
            body = b"".join([chunk async for chunk in response.body_iterator])
            payload = json.loads(body)
            if isinstance(payload, dict):
                payload["request_id"] = request_id
            headers = dict(response.headers)
            headers.pop("content-length", None)
            response = JSONResponse(payload, response.status_code, headers=headers,
                                    background=response.background)
    except Exception:
        logger.exception("Request failed (id=%s)", request_id)
        response = JSONResponse({"error": "internal_server_error", "request_id": request_id}, status_code=500)
    response.headers["X-Request-ID"] = request_id
    if request.url.path != "/metrics":
        # Bound label cardinality even when clients send arbitrary missing paths.
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        requests_total.labels(path, str(response.status_code)).inc()
        latency.labels(path).observe(time.perf_counter() - start)
    return response


@app.exception_handler(RequestValidationError)
async def validation_failed(request: Request, exc: RequestValidationError):
    details = [{"field": ".".join(map(str, error["loc"][1:])), "msg": error["msg"]}
               for error in exc.errors()]
    return JSONResponse({"error": "validation_failed", "details": details,
                         "request_id": request.state.request_id}, status_code=422)


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    return JSONResponse({"error": str(exc.detail), "request_id": request.state.request_id},
                        status_code=exc.status_code, headers=exc.headers)


@app.get("/healthz")
def healthz():
    return {"status": "ok", "model_version": model_version}


@app.post("/v1/models/eta:predict")
def predict(payload: PredictRequest):
    frame = pd.DataFrame([row.model_dump() for row in payload.instances], columns=feature_columns)
    predictions = [round(float(value), 1) for value in model.predict(frame)]
    if len(predictions) != len(payload.instances) or not all(math.isfinite(p) for p in predictions):
        raise ValueError("Invalid model output")
    return {"predictions": predictions, "model_version": model_version}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(registry), media_type="text/plain; version=0.0.4; charset=utf-8")
