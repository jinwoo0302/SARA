"""Speedup and 95% CI as reported in the paper.

Independent percentile bootstrap of the per-run median ratio, 10,000 resamples,
seed 0. `boot` and the array extraction are copied unchanged from the analysis
script that produced the paper's tables; only the command-line wrapper is new.

Usage:
  python experiments/ci.py results/table1_timing_dp/sdxl/raw_runs.json main_175
  python experiments/ci.py results/table1_timing_online/sdxl.json c1.5_N1
"""
import json
import sys
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def arrays(path, key):
    d = read(path)
    if isinstance(d, list):
        arms = [v for v in d if v['condition'] == key]
        fulls = [v for v in d if v['condition'] in ('FULL', 'full')]
        ids = sorted({v['prompt_index'] for v in arms})
        f = np.array([[v['core_ms'] for v in fulls if v['prompt_index'] == p] for p in ids]).T.flatten()
        a = np.array([[v['core_ms'] for v in arms if v['prompt_index'] == p] for p in ids]).T.flatten()
    elif 'raw_ms' in d:
        pid = np.asarray(d['prompt_ids'])
        ids = np.unique(pid)
        f = np.array([np.array(d['raw_ms']['FULL'])[pid == p] for p in ids]).T.flatten()
        a = np.array([np.array(d['raw_ms'][key])[pid == p] for p in ids]).T.flatten()
    else:
        f = np.asarray(d['per_run_full'])
        a = np.asarray(d['cells'][key]['per_run_ms'] if 'cells' in d else d['per_run_online'])
    return f, a


def boot(f, a, is_full=False):
    assert np.isfinite(f).all() and np.isfinite(a).all()
    assert (f > 0).all() and (a > 0).all()
    rng = np.random.default_rng(0)
    fm = np.median(rng.choice(f, (10000, len(f))), axis=1)
    am = np.median(rng.choice(a, (10000, len(a))), axis=1)
    q = lambda x: np.quantile(x, [.025, .975], method='linear').tolist()
    return dict(speed_ci=[1., 1.] if is_full else q(fm/am),
                latency_ci=q(fm) if is_full else q(am), full_latency_ci=q(fm))


if __name__ == '__main__':
    path, key = sys.argv[1], sys.argv[2]
    f, a = arrays(path, key)
    r = boot(f, a)
    print(json.dumps(dict(condition=key, n_full=len(f), n_arm=len(a),
                          full_median_ms=float(np.median(f)), arm_median_ms=float(np.median(a)),
                          speedup=float(np.median(f) / np.median(a)), **r), indent=1))
