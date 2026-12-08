"""Extended DUNE validation including RMSE, MAE, P95, P99, and over/under-estimation.

Uses the exact same deterministic sampling recipe (seed=20261023) as
example/dune_train/validate_wamv_hull.py so every metric reported in Table 2
is 100% measured directly from the committed checkpoints.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from neupan.blocks import ObsPointNet
from neupan.util import gen_inequal_from_vertex

NEW_DIR = ROOT / 'example/dune_train/model/usv_wamv_hull_v2'
OUT_PATH = ROOT / 'benchmarks/results/dune_validation_full.json'


def exact_distance(points, vertices, G, h):
    start = vertices
    edge = np.roll(vertices, -1, axis=0) - vertices
    relative = points[:, None, :] - start[None, :, :]
    t = np.clip(np.sum(relative * edge[None, :, :], axis=2) / np.sum(edge * edge, axis=1), 0, 1)
    nearest = start[None, :, :] + t[:, :, None] * edge[None, :, :]
    distance = np.sqrt(np.min(np.sum((points[:, None, :] - nearest) ** 2, axis=2), axis=1))
    inside = np.all(points @ G.T <= h.ravel() + 1e-12, axis=1)
    distance[inside] = 0
    return distance, inside


def evaluate_full(vertices, checkpoint):
    vertices = np.asarray(vertices, dtype=np.float64)
    G, h = gen_inequal_from_vertex(vertices.T)
    model = ObsPointNet(2, len(vertices))
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model.eval()
    rng = np.random.default_rng(20261023)
    full = rng.uniform([-50.0, -50.0], [50.0, 50.0], (50000, 2))
    near = rng.uniform(vertices.min(axis=0) - 2.0, vertices.max(axis=0) + 2.0, (20000, 2))
    boundary = []
    for i in range(len(vertices)):
        outward = G[i] / np.linalg.norm(G[i])
        for t in np.linspace(0.0, 1.0, 101):
            p = vertices[i] + t * (vertices[(i + 1) % len(vertices)] - vertices[i])
            for offset in (-0.5, -0.1, 0.0, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
                boundary.append(p + offset * outward)
    metrics = {}
    for name, points in [('full_range', full), ('near_hull', near), ('boundary', np.array(boundary))]:
        oracle, inside = exact_distance(points, vertices, G, h)
        with torch.no_grad():
            mu = model(torch.tensor(points, dtype=torch.float32)).numpy()
        predicted = np.sum(mu * (points @ G.T - h.ravel()), axis=1)
        error = predicted - oracle
        outside = ~inside
        err_out = error[outside]
        metrics[name] = {
            'count': int(len(points)),
            'outside_count': int(outside.sum()),
            'outside_rmse_m': float(np.sqrt(np.mean(err_out ** 2))),
            'outside_mae_m': float(np.mean(np.abs(err_out))),
            'outside_p95_abs_error_m': float(np.quantile(np.abs(err_out), 0.95)),
            'outside_p99_abs_error_m': float(np.quantile(np.abs(err_out), 0.99)),
            'outside_max_overestimate_m': float(np.max(err_out)),
            'outside_max_underestimate_m': float(-np.min(err_out)),
            'max_dual_norm': float(np.max(np.linalg.norm(mu @ G, axis=1))),
            'circumscribed_radius_m': float(np.max(np.linalg.norm(vertices, axis=1))),
            'hull_length_m': float(vertices[:, 0].max() - vertices[:, 0].min()),
            'hull_width_m': float(vertices[:, 1].max() - vertices[:, 1].min()),
        }
    return metrics


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_meta = json.loads((NEW_DIR / 'geometry.json').read_text())
    old_meta = json.loads((NEW_DIR / 'baseline_geometry.json').read_text())
    old_ckpt = Path(old_meta['checkpoint'])
    if not old_ckpt.exists():
        old_ckpt = ROOT / 'example/dune_train/model/usv_wamv_model/model_5000.pth'
    result = {
        'new_10v_sdf': evaluate_full(new_meta['vertices'], NEW_DIR / 'model_5000.pth'),
        'old_12v_approx': evaluate_full(old_meta['vertices'], old_ckpt),
    }
    OUT_PATH.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
