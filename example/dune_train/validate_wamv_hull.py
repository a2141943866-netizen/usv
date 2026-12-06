"""Validate hull metadata and learned distance accuracy against geometric/SOCP oracles.

The learned encoder remains approximate. Acceptance compares RMSE and 99th
percentile error against the original model on the same deterministic sampling
recipe, and checks near-hull clearance overestimation has not increased.
"""
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import cvxpy as cp
import numpy as np
import torch
import yaml
from neupan.blocks import ObsPointNet
from neupan.util import gen_inequal_from_vertex

NEW = ROOT / 'example/dune_train/model/usv_wamv_hull_v2'
torch.set_num_threads(1)


def exact_distance(points, vertices, G, h):
    start = vertices
    edge = np.roll(vertices, -1, axis=0)-vertices
    relative = points[:, None, :]-start[None, :, :]
    t = np.clip(np.sum(relative*edge[None, :, :], axis=2)/np.sum(edge*edge, axis=1), 0, 1)
    nearest = start[None, :, :]+t[:, :, None]*edge[None, :, :]
    distance = np.sqrt(np.min(np.sum((points[:, None, :]-nearest)**2, axis=2), axis=1))
    inside = np.all(points @ G.T <= h.ravel()+1e-12, axis=1)
    distance[inside] = 0
    return distance, inside


def evaluate(vertices, checkpoint):
    vertices = np.array(vertices)
    G, h = gen_inequal_from_vertex(vertices.T)
    model = ObsPointNet(2, len(vertices))
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model.eval()
    rng = np.random.default_rng(20261023)
    full = rng.uniform([-50., -50.], [50., 50.], (50000, 2))
    near = rng.uniform(vertices.min(axis=0)-2, vertices.max(axis=0)+2, (20000, 2))
    boundary = []
    for i in range(len(vertices)):
        outward = G[i]/np.linalg.norm(G[i])
        for t in np.linspace(0, 1, 101):
            p = vertices[i]+t*(vertices[(i+1)%len(vertices)]-vertices[i])
            for offset in (-.5, -.1, 0., .01, .05, .1, .2, .5, 1., 2.):
                boundary.append(p+offset*outward)
    metrics = {}
    for name, points in [('full_range', full), ('near_hull', near), ('boundary', np.array(boundary))]:
        oracle, inside = exact_distance(points, vertices, G, h)
        with torch.no_grad():
            mu = model(torch.tensor(points, dtype=torch.float32)).numpy()
        predicted = np.sum(mu*(points @ G.T-h.ravel()), axis=1)
        error = predicted-oracle
        outside = ~inside
        metrics[name] = {
            'count': len(points), 'outside_count': int(outside.sum()),
            'outside_rmse_m': float(np.sqrt(np.mean(error[outside]**2))),
            'outside_p99_abs_error_m': float(np.quantile(abs(error[outside]), .99)),
            'outside_max_overestimate_m': float(np.max(error[outside])),
            'outside_max_underestimate_m': float(-np.min(error[outside])),
            'inside_max_predicted_distance_m': float(np.max(predicted[inside])) if inside.any() else None,
            'max_dual_norm': float(np.max(np.linalg.norm(mu @ G, axis=1))),
            'finite': bool(np.isfinite(predicted).all()),
        }
    # Check the segment oracle independently against the actual training SOCP.
    variable = cp.Variable((len(vertices), 1), nonneg=True)
    p = cp.Parameter((2, 1))
    problem = cp.Problem(cp.Maximize(variable.T @ (G @ p-h)), [cp.norm(G.T @ variable) <= 1])
    sample = np.vstack([near[:30], full[:20], vertices, vertices.mean(axis=0)])
    oracle, _ = exact_distance(sample, vertices, G, h)
    errs=[]
    for point, d in zip(sample, oracle):
        p.value=point.reshape(2,1)
        problem.solve(solver='CLARABEL', tol_gap_abs=1e-9, tol_feas=1e-9, tol_gap_rel=1e-9)
        errs.append(abs(problem.value-d))
    metrics['oracle_socp_max_error_m'] = max(errs)
    return metrics


metadata = json.loads((NEW/'geometry.json').read_text())
train = yaml.safe_load((ROOT/'example/dune_train/usv_wamv_model.yaml').read_text())
assert metadata['vertices'] == train['robot']['vertices']
G, h = gen_inequal_from_vertex(np.array(metadata['vertices']).T)
np.testing.assert_array_equal(G, metadata['G'])
np.testing.assert_array_equal(h, metadata['h'])
assert metadata['sdf_sha256'] == hashlib.sha256((ROOT/'src/wamv_gz/models/wamv/wamv.sdf').read_bytes()).hexdigest()
old = json.loads((NEW/'baseline_geometry.json').read_text())
result = {
    'new': evaluate(metadata['vertices'], NEW/'model_5000.pth'),
    'old': evaluate(old['vertices'], old['checkpoint']),
    'checkpoint_sha256': hashlib.sha256((NEW/'model_5000.pth').read_bytes()).hexdigest(),
    'geometry_matches_source_and_training': True,
}
criteria = {}
for group in ('full_range', 'near_hull', 'boundary'):
    new, old_metrics = result['new'][group], result['old'][group]
    criteria[group+'_finite'] = new['finite']
    criteria[group+'_rmse_not_regressed'] = new['outside_rmse_m'] <= old_metrics['outside_rmse_m']
    criteria[group+'_p99_not_regressed'] = new['outside_p99_abs_error_m'] <= old_metrics['outside_p99_abs_error_m']
    criteria[group+'_inside_no_positive_clearance'] = new['inside_max_predicted_distance_m'] <= 1e-6
criteria['near_hull_overestimate_not_regressed'] = (
    result['new']['near_hull']['outside_max_overestimate_m']
    <= result['old']['near_hull']['outside_max_overestimate_m'])
criteria['oracle_matches_socp'] = bool(result['new']['oracle_socp_max_error_m'] < 1e-5)
result['criteria'] = criteria
result['accepted'] = all(criteria.values())
(NEW/'validation.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
if not result['accepted']:
    raise SystemExit('Checkpoint validation failed; keep the previous runtime configuration.')
