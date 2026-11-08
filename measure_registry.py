"""Reproduce registration, both gates, and paired live MLflow shadow requests."""
from pathlib import Path
import os
import signal
import subprocess
import sys
import time

import requests

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / 'measurements'
LOGS.mkdir(exist_ok=True)
env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
           PYTHONPATH=str(ROOT), MLFLOW_TRACKING_URI=os.environ.get('MLFLOW_TRACKING_URI', 'sqlite:///mlflow.db'))

env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]


def run(command, output):
    with open(ROOT / output, 'w') as out:
        subprocess.run([sys.executable, '-m', 'partB.eta_mlflow', command], cwd=ROOT,
                       env=env, stdout=out, stderr=None, check=True)


run('register', 'partB/registry.json')
run('gate', 'partB/gate_output.txt')
servers = []
try:
    for alias, port in [('prod', 5101), ('candidate', 5102)]:
        log = open(LOGS / f'mlflow_{alias}.log', 'w')
        process = subprocess.Popen([sys.executable, '-m', 'mlflow', 'models', 'serve',
                                    '-m', f'models:/eta-model@{alias}', '--env-manager', 'local',
                                    '--host', '127.0.0.1', '--port', str(port), '--workers', '1'],
                                   cwd=ROOT, env=env, stdout=log, stderr=log, start_new_session=True)
        servers.append((process, log))
        for _ in range(180):
            if process.poll() is not None:
                raise RuntimeError(f'{alias} server exited: see {log.name}')
            try:
                if requests.get(f'http://127.0.0.1:{port}/ping', timeout=1).status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(.25)
        else:
            raise RuntimeError(f'{alias} server did not become ready')
    run('shadow', 'partB/shadow_output.txt')
finally:
    for process, log in servers:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=30)
        log.close()
print('REGISTRY, GATES AND SHADOW COMPLETE')
