"""Smoke test verifying all 5 OE benchmark controllers produce finite bounded thrust."""
import numpy as np

from benchmarks.baselines import (
    HOCBFQPController,
    HybridAStarMPCController,
    KinematicMPCController,
    MPPI3DOFController,
    ProposedController,
)


def test_all_controllers_produce_finite_bounded_thrust():
    s = np.array([[0.0], [-3.2], [0.0], [0.5], [0.0], [0.0]])
    obs = np.array([[22.0, 22.0, 11.5], [2.5, -2.5, -1.6]])
    factories = [
        ProposedController,
        lambda: MPPI3DOFController(num_samples=64, device='cpu'),
        lambda: HOCBFQPController(envelope_mode='ellipsoid'),
        lambda: HOCBFQPController(envelope_mode='circle'),
        KinematicMPCController,
        HybridAStarMPCController,
    ]
    for factory in factories:
        ctrl = factory()
        ctrl.reset([0.0, -3.2, 0.0], [46.0, 0.0, 0.0])
        tl, tr, info = ctrl.step(s, obs)
        assert np.isfinite(tl) and np.isfinite(tr), f"{ctrl.name} non-finite thrust"
        assert abs(tl) <= 250.0 + 1e-6 and abs(tr) <= 250.0 + 1e-6
        assert info['t_total_ms'] >= 0.0
