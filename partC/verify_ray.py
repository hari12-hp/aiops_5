"""Run from the repository root: python -m partC.verify_ray."""
import json
import os
from concurrent.futures import ThreadPoolExecutor

import httpx
import ray
from ray import serve

from partC.eta_ray import build

ROW = dict(distance_km=12, n_stops=3, hour=10, weekday=2,
           traffic_index=.4, rain=0, weight_kg=5)
URL = "http://127.0.0.1:8002/v1/models/eta:predict"


def main():
    ray.init(num_cpus=2, include_dashboard=False)
    assert ray.cluster_resources()["CPU"] == 2
    serve.start(http_options={"host": "127.0.0.1", "port": 8002})
    ids = [f"customer-{i:04d}" for i in range(1000)]
    client = httpx.Client(timeout=90, trust_env=False,
                          limits=httpx.Limits(max_connections=16, max_keepalive_connections=16))

    def one(customer_id, beta=False):
        response = client.post(URL, json={"customer_id": customer_id, "instances": [ROW]},
                               headers={"X-Beta": "1"} if beta else {})
        response.raise_for_status()
        result = response.json()
        assert result["model_version"] == result["arm"]
        assert len(result["predictions"]) == 1
        return result["arm"]

    def arms(customers):
        with ThreadPoolExecutor(max_workers=8) as pool:
            return dict(zip(customers, pool.map(one, customers)))

    try:
        serve.run(build(weight=.2), name="eta", route_prefix="/")
        first = arms(ids)
        share = sum(arm == "v2" for arm in first.values()) / len(ids)
        assert abs(share - .2) <= .04, share
        print(json.dumps({"check": "candidate_share", "customers": 1000,
                          "weight": .2, "actual_share": share, "pass": True}), flush=True)
        subset = ids[:200]
        second = arms(subset)
        assert all(first[c] == second[c] for c in subset)
        print(json.dumps({"check": "repeat_stickiness", "customers": 200, "pass": True}), flush=True)
        # Remove the app so this checks new replica/router processes, not a no-op update.
        serve.delete("eta")
        serve.run(build(weight=.2), name="eta", route_prefix="/")
        redeployed = arms(subset)
        assert all(first[c] == redeployed[c] for c in subset)
        print(json.dumps({"check": "identical_redeploy", "customers": 200, "new_processes": True, "pass": True}), flush=True)
        serve.run(build(weight=.5), name="eta", route_prefix="/")
        expanded = arms(ids)
        retained = [c for c in ids if first[c] == "v2"]
        assert all(expanded[c] == "v2" for c in retained)
        print(json.dumps({"check": "monotonic_expansion", "weight": .5,
                          "old_candidate_customers": len(retained),
                          "new_candidate_customers": sum(v == "v2" for v in expanded.values()),
                          "moved_back_to_prod": 0, "pass": True}), flush=True)
        controls = [c for c in ids if expanded[c] == "v1"][:50]
        assert len(controls) == 50
        assert all(one(c, beta=True) == "v2" for c in controls)
        assert all(one(c) == "v1" for c in controls)
        print(json.dumps({"check": "header_override", "forced_requests": 50,
                          "normal_arm_restored": 50, "pass": True}), flush=True)
        print("Ray resources: " + json.dumps(ray.cluster_resources()), flush=True)
        print("Configured CPU reservation at max replicas: 2*.25 + 3*.25 + .1 = 1.35 <= 2", flush=True)
        print("ALL FIVE CHECKS PASSED", flush=True)
    finally:
        client.close()
        serve.shutdown()
        ray.shutdown()


if __name__ == "__main__":
    main()
