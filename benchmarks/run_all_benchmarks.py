"""Master checkpointed OE benchmark & ablation suite for L4 VM execution.

Every single stage and episode saves atomic JSON checkpoints under
benchmarks/results/ (and mirrors to ~/checkpoints/oe_benchmarks/), so restarting
this script after any interruption resumes cleanly from the exact next incomplete item.
"""

import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'src/neupan_wamv') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src/neupan_wamv'))

from benchmarks.baselines import (
    HOCBFQPController,
    HybridAStarMPCController,
    KinematicMPCController,
    MPPI3DOFController,
    ProposedController,
)
from benchmarks.gazebo_harness import run_gazebo_episode
from benchmarks.run_thrust_calibration import main as run_thrust_calib
from benchmarks.validate_dune_full import main as run_dune_val
from neupan.obstacles import select_obstacle_indices


RESULTS_DIR = ROOT / 'benchmarks/results'
CKPT_MIRROR = Path.home() / 'checkpoints/oe_benchmarks'


def mirror_checkpoints():
    CKPT_MIRROR.mkdir(parents=True, exist_ok=True)
    if RESULTS_DIR.exists():
        for p in RESULTS_DIR.rglob('*.json'):
            rel = p.relative_to(RESULTS_DIR)
            dst = CKPT_MIRROR / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)


def run_point_selector_empirical_test():
    """Real empirical verification for Fig. 5(b): 3 vessels + 200 real pts + 3m isolated buoy."""
    out = RESULTS_DIR / 'point_selector_empirical.json'
    if out.exists():
        print('[CKPT SKIP] point_selector_empirical.json')
        return json.loads(out.read_text())

    import yaml
    cfg = yaml.safe_load((ROOT / 'src/neupan_wamv/config/planner_usv3dof.yaml').read_text())
    verts = np.array(cfg['robot']['vertices'], dtype=float).T

    # 200 far real pier/bank points + 1 critical isolated low buoy at (3.0, 0.0)
    rng = np.random.default_rng(2026)
    real_pts = np.vstack((
        np.linspace(18.0, 45.0, 200),
        np.where(np.arange(200) % 2 == 0, 5.5, -5.5) + rng.normal(0, 0.05, 200),
    ))
    real_pts[:, 1] = [3.0, 0.0]  # isolated near buoy at index 1 (odd index!)
    real_vel = np.zeros_like(real_pts)
    real_grp = np.full(200, -1, dtype=np.int64)
    real_rad = np.zeros(200)
    real_rad[1] = 0.65  # buoy disk support (2*0.3 + 0.05)

    # 3 target vessels: each has 1 physical disk (group 0,1,2) + 36 COLREGs virtual pts (group 3,4,5)
    body_pts = np.array([[14.0, 20.0, 26.0], [0.5, -2.0, 1.5]])
    body_vel = np.array([[-1.0, 0.0, -0.8], [0.0, 0.9, 0.0]])
    body_grp = np.array([0, 1, 2], dtype=np.int64)
    body_rad = np.full(3, 2.205)

    virt_pts_list, virt_vel_list, virt_grp_list = [], [], []
    for k in range(3):
        ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        ring = body_pts[:, k:k+1] + 4.5 * np.vstack((np.cos(ang), np.sin(ang)))
        wall = body_pts[:, k:k+1] + np.vstack((-np.linspace(1.0, 20.0, 20), np.full(20, 1.5)))
        v_all = np.hstack((ring, wall))
        virt_pts_list.append(v_all)
        virt_vel_list.append(np.repeat(body_vel[:, k:k+1], v_all.shape[1], axis=1))
        virt_grp_list.append(np.full(v_all.shape[1], 3 + k, dtype=np.int64))
    virt_pts = np.hstack(virt_pts_list)  # 108 pts
    virt_vel = np.hstack(virt_vel_list)
    virt_grp = np.concatenate(virt_grp_list)
    virt_rad = np.zeros(virt_pts.shape[1])

    all_pts = np.hstack((real_pts, body_pts, virt_pts))
    all_vel = np.hstack((real_vel, body_vel, virt_vel))
    all_grp = np.concatenate((real_grp, body_grp, virt_grp))
    all_rad = np.concatenate((real_rad, body_rad, virt_rad))
    traj = np.zeros((3, 21))
    traj[0] = np.linspace(0.0, 3.6, 21)

    # 1. Proposed select_obstacle_indices (B=100, coverage_fraction=0.25)
    sel_prop = select_obstacle_indices(all_pts, all_vel, traj, verts, 0.1, 100, all_grp, 0.25, all_rad)
    # 2. Naive uniform decimation (B=100 across 311 points -> step ~3.1)
    sel_naive = np.linspace(0, all_pts.shape[1] - 1, 100).astype(int)

    def summarize(ix):
        is_buoy = bool(1 in set(ix.tolist()))
        bodies_kept = int(np.sum((ix >= 200) & (ix < 203)))
        virt_kept = int(np.sum(ix >= 203))
        real_kept = int(np.sum(ix < 200))
        return dict(
            total=int(len(ix)),
            near_3m_buoy_kept=is_buoy,
            vessel_bodies_kept=bodies_kept,
            colregs_virtual_kept=virt_kept,
            real_points_kept=real_kept,
            risk_slots_75=min(75, len(ix)),
            coverage_slots_25=max(0, len(ix) - 75),
        )

    res = {
        'input_counts': {'real': 200, 'vessel_bodies': 3, 'colregs_virtual': 108, 'total': int(all_pts.shape[1])},
        'proposed_select_by_clearance': summarize(sel_prop),
        'naive_uniform_decimation': summarize(sel_naive),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print('[CKPT SAVED] point_selector_empirical.json:', res)
    return res


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print('\n=== STAGE 0: DUNE FULL VALIDATION & POINT SELECTOR EMPIRICAL ===')
    run_dune_val()
    run_point_selector_empirical_test()
    mirror_checkpoints()

    print('\n=== STAGE 1: TABLE 3 GAZEBO 20-250 N THRUST FIDELITY CALIBRATION ===')
    run_thrust_calib()
    mirror_checkpoints()

    print('\n=== STAGE 2: TABLE 4 / FIG 4 NARROW BRIDGE SPAN (S1) CLOSED-LOOP COMPARISON ===')
    # Confined 5.0 m span has max symmetric bilateral clearance (5.0 - 2.414)/2 = 1.293 m;
    # set consistent desired clearance d_max=d_safe=0.85 m across all hull-aware controllers.
    s1_methods = [
        ('proposed', lambda: ProposedController(d_max=0.85)),
        ('mppi_3dof', lambda: MPPI3DOFController(num_samples=1024, d_safe=0.85, seed=42)),
        ('hocbf_ellip', lambda: HOCBFQPController(envelope_mode='ellipsoid')),
        ('hocbf_circle', lambda: HOCBFQPController(envelope_mode='circle')),
        ('kinematic_mpc', lambda: KinematicMPCController(d_max=0.85)),
        ('hybrid_astar_mpc', lambda: HybridAStarMPCController()),
    ]
    s1_results = {}
    for key, factory in s1_methods:
        s1_results[key] = run_gazebo_episode(
            'S1',
            factory,
            RESULTS_DIR / f'S1_{key}.json',
            RESULTS_DIR / f'logs/S1_{key}',
            z_min=0.15,
            z_max=2.50,
            enable_current=True,
            current_amp=0.25,
            enable_colregs=False,
        )
        mirror_checkpoints()

    print('\n=== STAGE 3: TABLE 5 / FIG 5 MULTI-VESSEL BRIDGE THROAT (S3) ABLATION STUDY ===')
    s3_ablations = [
        ('full_proposed', lambda: ProposedController(d_max=1.4), dict(
            z_min=0.15, z_max=2.50, enable_current=False, enable_colregs=True,
            enable_time_align=True, enable_target_switch=True, target_delay_sec=1.5,
        )),
        ('wo_3d_filter', lambda: ProposedController(d_max=1.4), dict(
            z_min=0.15, z_max=100.0, enable_current=False, enable_colregs=True,
            enable_time_align=True, enable_target_switch=True, target_delay_sec=1.5,
        )),
        ('wo_time_align', lambda: ProposedController(d_max=1.4), dict(
            z_min=0.15, z_max=2.50, enable_current=False, enable_colregs=True,
            enable_time_align=False, enable_target_switch=True, target_delay_sec=1.5,
        )),
        ('wo_risk_selector', lambda: ProposedController(d_max=1.4, naive_decimation=True), dict(
            z_min=0.15, z_max=2.50, enable_current=False, enable_colregs=True,
            enable_time_align=True, enable_target_switch=True, target_delay_sec=1.5,
        )),
        ('wo_target_switch', lambda: ProposedController(d_max=1.4), dict(
            z_min=0.15, z_max=2.50, enable_current=False, enable_colregs=True,
            enable_time_align=True, enable_target_switch=False, target_delay_sec=1.5,
        )),
    ]
    for key, factory, kwargs in s3_ablations:
        run_gazebo_episode(
            'S3',
            factory,
            RESULTS_DIR / f'S3_ablation_{key}.json',
            RESULTS_DIR / f'logs/S3_ablation_{key}',
            **kwargs,
        )
        mirror_checkpoints()

    print('\n=== STAGE 4: FIG 6(b) MULTI-SCENARIO TIMING & S2/S4 STRESS RUNS ===')
    run_gazebo_episode(
        'S2',
        lambda: ProposedController(d_max=0.95),
        RESULTS_DIR / 'S2_proposed.json',
        RESULTS_DIR / 'logs/S2_proposed',
        z_min=0.15, z_max=2.50, enable_current=True, current_amp=0.20, enable_colregs=False,
    )
    mirror_checkpoints()
    run_gazebo_episode(
        'S3',
        lambda: ProposedController(d_max=1.4),
        RESULTS_DIR / 'S4_proposed_current.json',
        RESULTS_DIR / 'logs/S4_proposed_current',
        z_min=0.15, z_max=2.50, enable_current=True, current_amp=0.25, enable_colregs=True,
        enable_time_align=True, enable_target_switch=True, target_delay_sec=1.0,
    )
    mirror_checkpoints()
    print('\nALL OE BENCHMARK STAGES COMPLETED!')


if __name__ == '__main__':
    main()
