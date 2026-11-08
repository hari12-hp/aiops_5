# SwiftParcel · Module 4 · da24b005

## A / REST service

SwiftParcel · Module 4 / Assignment 5 · da24b005 · 7 Nov 2026

Machine: remote Linux x86-64 container on AMD EPYC 9V74, Python 3.12.14. Three logical CPUs are visible, but the cgroup quota is 2 CPU cores; RAM is capped at 8 GiB. Everything ran on CPU. BLAS/OpenMP threads were set to 1, and the load client shared the container with the server.

The app loads one joblib bundle per worker, keeps row order, rounds to one decimal, validates ranges and infeasible routes, and gives matching request IDs in the header and JSON. The tests cover all these paths, including malformed input, both batch limits, metrics and a patched model failure. The clean-folder run passed 57 tests: 32 REST cases and 25 gate cases; all 32 REST cases also passed with v2 loaded.

### Four-second load runs · v1 · batch 1

| Clients | 1 worker RPS | p95 ms | p99 ms | 2 workers RPS | p95 ms |
| --- | --- | --- | --- | --- | --- |
| 1 | 499.82 | 2.3 | 2.8 | 471.77 | 2.4 |
| 2 | 606.46 | 4.2 | 5.5 | 793.18 | 3.6 |
| 4 | 548.12 | 11.0 | 14.2 | 789.56 | 9.1 |
| 8 | 555.25 | 22.1 | 27.7 | 827.74 | 17.4 |
| 16 | 549.65 | 43.1 | 98.0 | 820.12 | 33.8 |

All runs had zero errors. RPS above includes the last in-flight request drain; the original scheduled-duration RPS and request counts are also saved in partA/loadtest_results.json. Each level ran for 4 s with persistent connections and no other benchmark running.

Saturation starts around 2 clients: throughput stays near 548–606 RPS after that, while latency rises. Little’s Law gives L = λW: at 2 clients, 606.46 × 0.003291 = 2.00; at 16, 549.65 × 0.028986 = 15.93. The extra clients mainly wait. Best observed capacity under p95 ≤ 80 ms is 606.46 RPS at concurrency 2 (p95 4.2 ms), rather than an extrapolated limit.

At concurrency 1, batch 1 costs 1.983 ms/row and batch 100 costs 0.02794 ms/row (71.0× lower). HTTP, validation, DataFrame setup and inference overhead are shared across the batch; this does not mean an individual row gets its answer faster.

The change was one worker → two workers, to use both CPU cores and try for roughly 2× capacity. It reached 827.74 RPS at concurrency 8 (p95 17.4 ms), which is 1.36× or 36.5% more, so it did not double. The shared client, JSON work and CPU quota remain bottlenecks; i wouldnt add more workers without measuring. These short closed-loop runs do not establish sustained open-loop capacity.

We report p95/p99 because slow-tail deliveries affect real customers even when the mean looks fine. The mean hides queueing spikes, while these percentiles show how often requests get close to or cross the SLO.

![Observed capacity, one and two workers](assets/capacity.png)

## B / Registry, gate and shadow

SQLite tracking · eta-model · fresh seed 99 · 200 single-row timings

EtaPyfunc loads the bundle from an MLflow artifact and returns eta_minutes (one decimal) plus model_version. Both registrations include a signature, an input example, code and pinned pip requirements. Tracking and registry both follow MLFLOW_TRACKING_URI; the measured store was sqlite:///mlflow.db. Registration is repeatable by bundle checksum, and the gate only recommends a release: it does not move aliases.

| Registry version | Bundle | Alias |
| --- | --- | --- |
| 1 | v1 / Ridge | prod |
| 2 | v2 / gradient boosting | candidate |

### Fresh-data metrics · 2,000 rows

| Metric | prod / v1 | candidate / v2 |
| --- | --- | --- |
| Overall MAE, min | 11.95530 | 6.10485 |
| Rush MAE, min | 19.67986 | 8.57951 |
| Rain MAE, min | 11.62274 | 6.28531 |
| Single-row p95, ms | 1.936 | 1.721 |

Overall relative gain is 48.94%. Rush means hours 7–9 or 16–19; rain means rain == 1. Each model was warmed once, then timed over 200 separate single-row pyfunc predictions; this includes local schema/wrapper work but no HTTP. The gate needs at least 3% overall gain, candidate p95 ≤ 10 ms, and each slice MAE ≤ 1.05 × prod; decide() uses inclusive limits and rejects missing or non-finite metrics.

| Gate | MAE gain | p95 ≤ 10 ms | Rush / rain | Promote |
| --- | --- | --- | --- | --- |
| Default (gain ≥ 3%) | pass | pass | pass / pass | true |
| Gain ≥ 60% | fail | pass | pass / pass | false |

The strict run was measured separately: prod p95 1.833 ms, candidate 1.749 ms. Test cases cover values exactly on, just inside and just outside the gain, latency and both slice thresholds, plus invalid metrics and zero-error baselines. Full outputs are in partB/gate_output.txt.

### Paired live shadow · 200 rows, one request per row per server

| Measurement | Observed |
| --- | --- |
| Mean absolute prediction difference | 9.4845 min |
| Requests differing by more than 10 min | 35.0% |
| prod HTTP p95 | 5.231 ms |
| candidate HTTP p95 | 5.915 ms |

Both servers really ran with mlflow models serve, on ports 5101 and 5102. Every one of the first 200 fresh CSV rows went to both servers, paired concurrently with one request per arm; each server was warmed once. Timings include HTTP and response download, and the raw paired differences and latencies are saved in partB/shadow_output.txt.

i would release v2 to a 10% canary, since MAE improves by 48.94% and both tested slices improve. Still, 35% of predictions move by over 10 minutes, so i wouldnt jump straight to all customers. The default gate supports that limited rollout, while the 60% gate correctly says no. Moving an alias changes registry metadata, but a running server keeps the model object it resolved and loaded at startup. To pick it up without dropping requests, either start and warm replacement replicas then switch traffic while old requests drain, or load the new model beside the old one and atomically swap the active reference while in-flight calls keep theirs.

## C / Sticky canary

Real Ray Serve HTTP requests · exactly 2 Ray CPUs · stable customer buckets

The router uses the first 64 bits of SHA-256(customer_id) and sends a customer to v2 when its bucket is below weight × 2^64. There is no per-request random draw. Increasing weight only expands the candidate interval, so an existing candidate stays there; X-Beta: 1 overrides only that request. The response includes both the selected arm and the bundle version.

| Verification | Measured evidence |
| --- | --- |
| 1,000 distinct IDs, weight 0.2 | 213 candidate / 1,000 = 21.3%; allowed 16–24% |
| Repeat calls | 200 / 200 kept the same arm |
| Delete app, recreate identical app | 200 / 200 kept the same arm in new processes |
| Raise weight from 0.2 to 0.5 | 509 candidate; all original 213 retained; 0 moved back |
| Force X-Beta: 1 | 50 / 50 prod customers forced to candidate; normal arm restored |

verify_ray.py makes assertions on actual HTTP responses and also checks that model_version matches arm. It deletes and recreates the app for the redeploy check, rather than relying on a no-op update. All five checks passed; the printed resource dictionary confirms CPU: 2.0. Evidence is in partC/verify_output.txt.

### Why built-in hash() is wrong here

Python salts string hashes between interpreter processes and restarts. The same customer could land in different buckets on another replica or after redeploy, so the experiment would quietly change membership. SHA-256 gives a repeatable bucket without needing to force PYTHONHASHSEED.

### Why stickiness matters

For the ETA product, repeat customers should not see a quote jump just because the next request got a different model; stable routing also keeps a delivery workflow consistent. For analysis, keeping a customer in one arm reduces crossover and makes customer-level attribution meaningful. i would analyse customers as the experiment unit, since request-heavy customers otherwise dominate the result; 20% of customers is not a promise of 20% of requests.

### Autoscaling choices

Production has two replicas; candidate autoscaling starts at one and caps at three, with target_ongoing_requests = 4 and a per-replica limit of 16. A target of four allows a little queueing for this small CPU model, while the five-second upscale delay avoids reacting to a single blip. Metrics arrive every two seconds over a ten-second lookback, and a thirty-second downscale delay gives the extra replica time to drain instead of flapping. Three is a conservative ceiling: at 0.25 CPU per model replica plus 0.1 for the router, the maximum reservation is 2 × 0.25 + 3 × 0.25 + 0.1 = 1.35 CPUs, leaving headroom inside the two-CPU budget.

Fractional CPU reservations control scheduling, not hard CPU isolation; thread limits still matter. The extra_work_ms argument adds a configurable candidate-only delay, useful for later queueing experiments. Automatic scale-out to three replicas was configured but not stress-tested.

## D / Release checks and limits

Smoke gate · explicit rollback thresholds · final submission check

smoke_eta.py passed 10 checks against the v1 REST service and exited 0. It checks health, finite output shape, the expected version, request IDs, longer-distance sanity, heavier-traffic sanity, positive/plausible ETA, invalid-input HTTP 422, one version across the probe, and p95 latency. The 50 timed requests had p95 2.504 ms against an 80 ms limit. A deliberately wrong expected version and a 0.0001 ms latency limit both exited 1; outputs are saved in partD/.

### Abort criteria for a 10% v2 canary

| Metric | Abort threshold and window |
| --- | --- |
| Error rate by arm | v2 5xx + timeouts > 1%, or > prod by 0.5 percentage points, in two consecutive 5-min windows; ≥ 200 candidate requests per window. |
| Customer-visible p95 | v2 end-to-end p95 > 80 ms in three consecutive 1-min windows; ≥ 100 candidate requests per window. |
| Observed delivery MAE | On mature delivery labels, v2 MAE > matched prod by 5% for overall, rush or rain in two daily windows; ≥ 200 labels per compared arm/slice. |
| Prediction validity | Any non-finite or non-positive ETA on a valid delivery: abort immediately; continuous check with a 1-min audit window. |

The error and latency windows use arm labels and the same request mix; error rates exclude client-side 422s. Label comparisons use completed deliveries assigned by customer, with rush/rain slices fixed before the run. Insufficient samples mean hold the rollout, not assume success. Abort means set candidate traffic to zero, keep prod serving, and drain in-flight candidate requests; the numbers above are proposed operating rules, not a claim of a live production rollout.

### What was checked at the end

A fresh folder regenerated the original data/models, passed the unit tests with v1 and the REST tests with v2, registered two fresh MLflow versions in SQLite, and completed both gates and the paired live shadow. Load runs were repeated after dependency pinning. Real Ray verification passed all five assertions on two CPUs. The zip has the required partA/ through partD/ paths, report and output files; it excludes model bundles, databases, generated datasets, virtual environments and caches. README.md contains the setup and reproduction commands, and requirements.lock records the exact measured environment.

### Not tested

No real courier traffic or real delivery labels; no long soak/open-loop load run, multiple hosts, TLS/auth layer, or live zero-downtime model swap. Ray scaling to its maximum and nonzero extra_work_ms were not stress-tested. The four abort criteria were proposed, not exercised in a real 10% rollout. Python 3.10/3.11 were not run; Python 3.12.14 was. Two-worker Prometheus counters are per process in this setup; global production metrics need per-worker scraping or Prometheus multiprocess collection. Hidden evaluator tests are not available.

### Sources and reuse

Provided Assignment_Starter.zip: eta_data.py reused unchanged; load_test.py reused with three measurement fields added (mean_ms, wall_s, achieved_rps). No lecture notebook files were supplied or copied. Interface and grading requirements came from Mod4_Assignment_Student.pdf. API references: MLflow model aliases and pyfunc docs (mlflow.org/docs/latest/model-registry/ and mlflow.org/docs/latest/api_reference/python_api/mlflow.pyfunc.html); Ray Serve configuration docs (docs.ray.io/en/latest/serve/configure-serve-deployment.html); FastAPI validation/error docs (fastapi.tiangolo.com/tutorial/handling-errors/).
