import re
from uuid import UUID

import numpy as np
import pytest
from fastapi.testclient import TestClient

from partA import eta_app

ROW = dict(distance_km=12.5, n_stops=3, hour=10, weekday=2,
           traffic_index=0.4, rain=0, weight_kg=5)
URL = "/v1/models/eta:predict"


@pytest.fixture
def client():
    with TestClient(eta_app.app) as client:
        yield client


def test_valid_request(client):
    response = client.post(URL, json={"instances": [ROW]})
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == eta_app.model_version
    assert len(body["predictions"]) == 1
    assert body["predictions"][0] == round(body["predictions"][0], 1)


def test_batch_order(client, monkeypatch):
    class DistanceModel:
        def predict(self, frame):
            return np.array(frame["distance_km"]) + .1234
    monkeypatch.setattr(eta_app, "model", DistanceModel())
    rows = [dict(ROW, distance_km=d) for d in [40, 2, 19]]
    assert client.post(URL, json={"instances": rows}).json()["predictions"] == [40.1, 2.1, 19.1]


@pytest.mark.parametrize("field,value", [
    ("distance_km", 0), ("distance_km", 501), ("n_stops", 0), ("n_stops", 61),
    ("hour", 24), ("weekday", 7), ("traffic_index", -0.1), ("traffic_index", 1.01),
    ("rain", 2), ("weight_kg", 0), ("weight_kg", 1001), ("n_stops", 2.5), ("hour", "noon")])
def test_invalid_field(client, field, value):
    response = client.post(URL, json={"instances": [dict(ROW, **{field: value})]})
    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "validation_failed"
    assert any(field in item["field"] and item["msg"] for item in body["details"])


def test_missing_field(client):
    row = dict(ROW)
    del row["rain"]
    assert client.post(URL, json={"instances": [row]}).status_code == 422


def test_wrong_payload_type(client):
    assert client.post(URL, json={"instances": "oops"}).status_code == 422


def test_nonfinite(client):
    assert client.post(URL, content='{"instances":[{"distance_km":NaN}]}',
                       headers={"Content-Type": "application/json"}).status_code == 422


def test_infeasible(client):
    response = client.post(URL, json={"instances": [dict(ROW, distance_km=151, n_stops=21)]})
    assert response.status_code == 422
    assert "infeasible" in response.text


@pytest.mark.parametrize("updates", [{"distance_km": 150, "n_stops": 21},
                                     {"distance_km": 151, "n_stops": 20}])
def test_feasible_cross_field_boundary(client, updates):
    assert client.post(URL, json={"instances": [dict(ROW, **updates)]}).status_code == 200


@pytest.mark.parametrize("size,status", [(0, 422), (1, 200), (500, 200), (501, 422)])
def test_batch_limits(client, size, status):
    assert client.post(URL, json={"instances": [ROW] * size}).status_code == status


@pytest.mark.parametrize("valid", [True, False])
def test_request_id_echo(client, valid):
    response = client.post(URL, json={"instances": [ROW] if valid else []},
                           headers={"X-Request-ID": "parcel-test-19"})
    assert response.headers["X-Request-ID"] == "parcel-test-19"
    assert response.json()["request_id"] == "parcel-test-19"


@pytest.mark.parametrize("valid", [True, False])
def test_request_id_generation(client, valid):
    response = client.post(URL, json={"instances": [ROW] if valid else []})
    request_id = response.headers["X-Request-ID"]
    assert str(UUID(request_id)) == request_id
    assert response.json()["request_id"] == request_id


def test_health_and_missing_route(client):
    response = client.get("/healthz")
    assert response.json()["status"] == "ok"
    assert response.json()["model_version"] == eta_app.model_version
    response = client.get("/missing")
    assert response.status_code == 404
    assert response.headers["X-Request-ID"] == response.json()["request_id"]


def test_metrics(client):
    before = client.get("/metrics").text
    client.post(URL, json={"instances": [ROW]})
    client.post(URL, json={"instances": []})
    after = client.get("/metrics").text
    assert 'eta_requests_total{path="/v1/models/eta:predict",status="200"}' in after
    assert 'eta_requests_total{path="/v1/models/eta:predict",status="422"}' in after
    assert re.search(r'eta_request_latency_seconds_bucket\{[^}]*le="\+Inf"', after)
    assert "eta_request_latency_seconds_sum" in after
    assert "eta_request_latency_seconds_count" in after
    assert 'path="/metrics"' not in after
    assert client.get("/metrics").text == after
    assert before != after


def test_inference_failure_is_generic(client, monkeypatch):
    class BrokenModel:
        def predict(self, frame):
            raise RuntimeError("private model path and credentials")
    monkeypatch.setattr(eta_app, "model", BrokenModel())
    response = client.post(URL, json={"instances": [ROW]}, headers={"X-Request-ID": "broken"})
    assert response.status_code == 500
    assert response.json() == {"error": "internal_server_error", "request_id": "broken"}
    assert response.headers["X-Request-ID"] == "broken"
    assert "private" not in response.text
