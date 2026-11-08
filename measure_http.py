"""Reproduce Part A load and Part D smoke measurements. Run while other services are stopped."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

import requests

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable
(ROOT / 'measurements').mkdir(exist_ok=True)
env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
           PYTHONPATH=str(ROOT), ETA_MODEL='data/eta_v1.joblib')

def server(workers):
    log = open(ROOT / 'measurements' / f'uvicorn_{workers}.log', 'w')
    process = subprocess.Popen([PYTHON, '-m', 'uvicorn', 'partA.eta_app:app', '--host',
                                '127.0.0.1', '--port', '8000', '--workers', str(workers),
                                '--no-access-log'], cwd=ROOT, env=env, stdout=log, stderr=log,
                                start_new_session=True)
    for _ in range(150):
        if process.poll() is not None: raise RuntimeError('uvicorn failed')
        try:
            if requests.get('http://127.0.0.1:8000/healthz', timeout=1).status_code == 200:
                # Warm both workers before recording.
                for _ in range(30): requests.get('http://127.0.0.1:8000/healthz', timeout=2)
                return process, log
        except requests.RequestException: pass
        time.sleep(.2)
    raise RuntimeError('uvicorn startup timed out')

def stop(process, log):
    import signal
    os.killpg(process.pid, signal.SIGTERM)
    process.wait(timeout=20)
    log.close()

def load(name, concurrency, batch=1):
    path = ROOT / 'measurements' / (name + '.json')
    command = [PYTHON, 'load_test.py', '--url', 'http://127.0.0.1:8000/v1/models/eta:predict',
               '--data', 'data/eta_sample.csv', '--concurrency', *map(str, concurrency),
               '--duration', '4', '--batch', str(batch), '--out', str(path)]
    result = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True, check=True)
    (ROOT / 'measurements' / (name + '.txt')).write_text(result.stdout + result.stderr)
    print(name, result.stdout, flush=True)
    return json.loads(path.read_text())

result = {'method': 'Closed-loop supplied load_test.py, 4 seconds per level; mean and wall time instrumented.',
          'duration_seconds': 4, 'slo_p95_ms': 80, 'model': 'v1',
          'thread_limits': {'OPENBLAS_NUM_THREADS': 1, 'OMP_NUM_THREADS': 1, 'MKL_NUM_THREADS': 1}}
process, log = server(1)
try:
    result['baseline_workers_1'] = load('baseline', [1, 2, 4, 8, 16])
    result['batch_1'] = load('batch1', [1], 1)[0]
    result['batch_100'] = load('batch100', [1], 100)[0]
    smoke = subprocess.run([PYTHON, 'partD/smoke_eta.py', '--url', 'http://127.0.0.1:8000',
                            '--expect-version', 'v1'], cwd=ROOT, env=env, text=True, capture_output=True)
    (ROOT / 'partD/smoke_output.txt').write_text(smoke.stdout + smoke.stderr)
    assert smoke.returncode == 0, smoke.stdout
    # Check that both version and latency failures really abort.
    negative = []
    for extra in [ ['--expect-version', 'v2'], ['--expect-version', 'v1', '--max-p95-ms', '.0001'] ]:
        check = subprocess.run([PYTHON, 'partD/smoke_eta.py', '--url', 'http://127.0.0.1:8000', *extra],
                               cwd=ROOT, env=env, text=True, capture_output=True)
        assert check.returncode == 1
        negative.append({'args': extra, 'exit_code': check.returncode, 'output': json.loads(check.stdout)})
    (ROOT / 'partD/smoke_negative_checks.json').write_text(json.dumps(negative, indent=2))
finally:
    stop(process, log)
process, log = server(2)
try:
    result['improved_workers_2'] = load('workers2', [1, 2, 4, 8, 16])
finally:
    stop(process, log)
(ROOT / 'partA/loadtest_results.json').write_text(json.dumps(result, indent=2))
print('LOAD AND SMOKE COMPLETE', flush=True)
