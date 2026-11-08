"""HTTP release check. A failed check or connection error exits with status 1."""
import argparse
import json
import math
import time

import requests

ROW = dict(distance_km=12, n_stops=3, hour=10, weekday=2,
           traffic_index=.2, rain=0, weight_kg=5)
PATH = "/v1/models/eta:predict"


def run(url, expect_version, max_p95_ms=80):
    endpoint = url.rstrip("/")
    if not endpoint.endswith(PATH):
        endpoint += PATH
    base = endpoint[:-len(PATH)]
    checks = []

    def check(name, condition, detail=None):
        checks.append({"check": name, "pass": bool(condition), "detail": detail})

    with requests.Session() as session:
        def predict(rows):
            response = session.post(endpoint, json={"instances": rows}, timeout=10)
            response.raise_for_status()
            return response, response.json()

        health = session.get(base + "/healthz", timeout=10)
        check("health", health.status_code == 200 and health.json().get("status") == "ok")
        response, body = predict([ROW])
        values = body.get("predictions", [])
        numeric = len(values) == 1 and isinstance(values[0], (int, float)) and math.isfinite(values[0])
        check("prediction_shape_and_finiteness", numeric)
        check("expected_version", body.get("model_version") == expect_version,
              body.get("model_version"))
        check("request_id", bool(response.headers.get("X-Request-ID")) and
              response.headers.get("X-Request-ID") == body.get("request_id"))
        _, sanity = predict([ROW, dict(ROW, distance_km=70), dict(ROW, traffic_index=.9)])
        baseline, longer, traffic = sanity["predictions"]
        check("longer_distance_does_not_shorten_eta", longer >= baseline,
              {"base": baseline, "longer": longer})
        check("heavier_traffic_does_not_shorten_eta", traffic >= baseline,
              {"base": baseline, "traffic": traffic})
        check("eta_is_positive_and_plausible", all(0 < p < 2000 for p in sanity["predictions"]))
        invalid = session.post(endpoint, json={"instances": [dict(ROW, distance_km=-1)]}, timeout=10)
        check("invalid_input_422", invalid.status_code == 422, invalid.status_code)
        times, versions = [], set()
        for _ in range(50):
            start = time.perf_counter()
            _, result = predict([ROW])
            times.append((time.perf_counter() - start) * 1000)
            versions.add(result.get("model_version"))
        times.sort()
        p95 = times[math.ceil(.95 * len(times)) - 1]
        check("single_version_during_probe", versions == {expect_version}, sorted(versions))
        check("p95_latency", p95 <= max_p95_ms, {"p95_ms": p95, "limit_ms": max_p95_ms})
    return {"checks": checks, "success": all(c["pass"] for c in checks)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--expect-version", required=True)
    parser.add_argument("--max-p95-ms", type=float, default=80)
    args = parser.parse_args()
    try:
        if not math.isfinite(args.max_p95_ms) or args.max_p95_ms <= 0:
            raise ValueError("max-p95-ms must be positive and finite")
        result = run(args.url, args.expect_version, args.max_p95_ms)
    except Exception as exc:
        result = {"success": False, "error": str(exc)}
    print(json.dumps(result, indent=2))
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
