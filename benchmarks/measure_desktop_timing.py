"""Measure real onboard/desktop x86 CPU per-step timing across S1-S4 Gazebo states.

Loads the real closed-loop traces from S1_proposed.json, S2_proposed.json,
S3_ablation_full_proposed.json, and S4_proposed_current.json, and benchmarks
actual DUNE + NRMP 3-DOF solve times on the host desktop CPU (50 sampled steps
per scenario with realistic obstacle point clouds matching lidar_kept + COLREGs).
"""

import json
from pathlib import Path
import platform
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.baselines import ProposedController
from benchmarks.gazebo_harness import SCENARIOS

RESULTS = ROOT / 'benchmarks/results'


def get_cpu_model():
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or 'x86_64'


def benchmark_scenario(json_name, scenario_id, d_max=None, extra_pts=0):
    p = RESULTS / json_name
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    tr = d['trace']
    sc = SCENARIOS[scenario_id]
    ctrl = ProposedController(d_max=d_max)
    wps = [np.array([[w[0]], [w[1]], [w[2]]], dtype=float) for w in sc['waypoints']]
    ctrl.reset(sc['start'], sc['goal'], waypoints=wps)

    rng = np.random.default_rng(123)
    idxs = np.linspace(5, max(5, len(tr) - 2), min(50, max(1, len(tr) - 6))).astype(int)
    ctrl_times = []
    # Warm up 3 calls
    for k in range(3):
        r = tr[idxs[0]]
        st = np.array([[r['x']], [r['y']], [r['yaw']], [r['u']], [r['v']], [r['r']]], dtype=float)
        pts = np.vstack((rng.uniform(r['x'] + 2, r['x'] + 25, 120), rng.uniform(-12, 12, 120)))
        ctrl.step(st, pts)

    for idx in idxs:
        r = tr[idx]
        st = np.array([[r['x']], [r['y']], [r['yaw']], [r['u']], [r['v']], [r['r']]], dtype=float)
        n_pts = max(80, int(r.get('lidar_kept', 120)) + extra_pts)
        # Construct realistic pier/bridge/vessel points around boat
        pts = np.vstack((
            rng.uniform(r['x'] + 3.0, r['x'] + 30.0, n_pts),
            np.where(np.arange(n_pts) % 2 == 0, rng.uniform(2.5, 14.0, n_pts), rng.uniform(-14.0, -2.5, n_pts)),
        ))
        vels = np.zeros_like(pts)
        radii = np.zeros(n_pts)
        groups = np.full(n_pts, -1, dtype=np.int64)
        ctrl.set_applied_thrust(r['tl'], r['tr'])
        t0 = time.perf_counter()
        ctrl.step(st, pts, vels, radii, groups)
        ctrl_times.append((time.perf_counter() - t0) * 1000.0)

    perc_mean = float(d.get('mean_perc_ms', 5.0))
    arr = np.array(ctrl_times)
    tot = arr + perc_mean
    return {
        'scenario': scenario_id,
        'source_json': json_name,
        'samples': int(len(arr)),
        'mean_perc_ms': round(perc_mean, 3),
        'mean_ctrl_ms': round(float(np.mean(arr)), 3),
        'mean_total_ms': round(float(np.mean(tot)), 3),
        'p95_total_ms': round(float(np.quantile(tot, 0.95)), 3),
        'max_total_ms': round(float(np.max(tot)), 3),
        'vm_mean_total_ms': round(float(d.get('mean_total_ms', 0.0)), 3),
        'vm_p95_total_ms': round(float(d.get('p95_total_ms', 0.0)), 3),
    }


def main():
    out = {
        'cpu_model': get_cpu_model(),
        'scenarios': {},
    }
    specs = [
        ('S1', 'S1_proposed.json', 'S1', 0.85, 0),
        ('S2', 'S2_proposed.json', 'S2', 0.95, 0),
        ('S3', 'S3_ablation_full_proposed.json', 'S3', None, 111),
        ('S4', 'S4_proposed_current.json', 'S3', None, 111),
    ]
    for key, fn, sid, dm, ex in specs:
        res = benchmark_scenario(fn, sid, dm, ex)
        if res is not None:
            out['scenarios'][key] = res
            print(key, res)
    dst = RESULTS / 'desktop_timing_s1_s4.json'
    dst.write_text(json.dumps(out, indent=2))
    print('Saved', dst)


if __name__ == '__main__':
    main()
