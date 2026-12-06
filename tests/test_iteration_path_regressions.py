"""Regressions for per-cycle convergence and degenerate path input handling."""
import warnings
from types import SimpleNamespace, MethodType

import numpy as np
import pytest
import torch

from neupan.blocks.initial_path import InitialPath
from neupan.blocks.pan import PAN
from neupan.robot import robot


def make_path(waypoints=None, **kwargs):
    hull = robot(kinematics='usv', length=3., width=2., receding=4, step_time=.1)
    return InitialPath(4, .1, 1., hull, waypoints=waypoints, **kwargs)


class RecordingNRMP:
    def __init__(self):
        self.calls = []
        self.warm_start = object()
        self.obstacle_points = None

    def __call__(self, state, control, *_args):
        self.calls.append((state, control))
        return state, control, torch.zeros(1)


def test_forward_convergence_cache_is_local_to_one_cycle_and_keeps_warm_start():
    solver = RecordingNRMP()
    module = SimpleNamespace(iter_num=2, iter_threshold=.1, no_obs=True,
        dune_layer=None, nrmp_layer=solver, nrmp_max_num=10,
        current_nom_values=[None, None, None, None])
    module.stop_criteria = MethodType(PAN.stop_criteria, module)
    module.clear_observation = MethodType(PAN.clear_observation, module)
    state, control = torch.zeros((6, 5)), torch.ones((2, 4))
    warm_start = solver.warm_start
    for cycle in range(2):
        before = len(solver.calls)
        PAN.forward(module, state, control, state[:3], torch.ones(4))
        assert len(solver.calls)-before == 2, f'cycle {cycle} reused previous convergence values'
        assert solver.warm_start is warm_start
        assert solver.calls[-1][1] is control


@pytest.mark.parametrize('change,expected_stop', [(0., True), (1., False)])
def test_empty_dual_columns_use_state_control_convergence(change, expected_stop):
    old_state, old_control = torch.zeros((6, 2)), torch.zeros((2, 1))
    empty_duals = [torch.zeros((4, 0))]
    module = SimpleNamespace(iter_threshold=.1, nrmp_max_num=10,
        current_nom_values=[old_state, old_control, empty_duals, empty_duals])
    stopped = PAN.stop_criteria(module, old_state+change, old_control, empty_duals, empty_duals)
    assert bool(stopped) == expected_stop


def test_repeated_start_and_consecutive_line_waypoints_do_not_create_zero_segments():
    path = make_path([[0., 0., .3], [0., 0., .3], [2., 0., .3], [2., 0., .3]])
    original = [point.copy() for point in path.waypoints]
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        path.init_path_with_state(np.zeros((3, 1)))
        first = np.hstack(path.initial_path)
        path.init_path_with_state(np.zeros((3, 1)))
        second = np.hstack(path.initial_path)
    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(first[:2, -1], [2., 0.])
    assert len(path.waypoints) == len(original)
    for actual, expected in zip(path.waypoints, original):
        np.testing.assert_array_equal(actual, expected)


def test_waypoint_update_deduplicates_line_segments_without_mutating_inputs():
    path = make_path()
    waypoints = [np.array(p).reshape(3, 1) for p in
        [[0., 0., 1.2], [0., 0., 1.2], [3., 0., 1.2], [3., 0., 1.2]]]
    original = [point.copy() for point in waypoints]
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        path.set_ipath_with_waypoints(waypoints)
    assert np.isfinite(np.hstack(path.initial_path)).all()
    np.testing.assert_allclose(path.initial_path[-1][:2, 0], [3., 0.])
    for actual, expected in zip(waypoints, original):
        np.testing.assert_array_equal(actual, expected)


def test_coincident_start_goal_has_finite_stationary_reference_while_braking():
    path = make_path()
    pose = np.array([[4.], [2.], [.4]])
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        path.update_initial_path_from_goal(pose, pose.copy())
        state = np.vstack((pose, [[.3], [0.], [0.]]))
        assert not path.check_arrive(state)
        nominal, _, reference, speeds = path.generate_nom_ref_state(state, np.zeros((2, 4)), 1.)
    assert np.isfinite(nominal).all()
    assert np.isfinite(reference).all()
    np.testing.assert_allclose(reference[:2], np.repeat(pose[:2], 5, axis=1))
    np.testing.assert_array_equal(speeds, np.zeros(4))


def test_zero_interval_explicit_path_keeps_terminal_reference_finite():
    path = make_path()
    point = np.array([4., 2., .4, 1.]).reshape(4, 1)
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        path.set_initial_path([point.copy(), point.copy()])
    state = np.array([4., 2., .4, .3, 0., 0.]).reshape(6, 1)
    nominal, _, reference, speeds = path.generate_nom_ref_state(state, np.zeros((2, 4)), 1.)
    assert np.isfinite(nominal).all() and np.isfinite(reference).all()
    np.testing.assert_array_equal(speeds, np.zeros(4))


def test_average_interval_uses_scalar_coordinates_without_deprecation():
    path = make_path()
    points = [np.array([0., 0., 0., 1.]).reshape(4, 1),
              np.array([3., 4., 0., 1.]).reshape(4, 1)]
    with warnings.catch_warnings():
        warnings.simplefilter('error', DeprecationWarning)
        assert path.cal_average_interval(points) == 5.


def test_terminal_interpolation_returns_a_copy_and_does_not_rewrite_stored_yaw():
    path = make_path()
    endpoint = np.array([3., 0., 4*np.pi+.2, 1.]).reshape(4, 1)
    path.curve_list, path.curve_index = [[endpoint]], 0
    original = endpoint.copy()
    reference, index = path.find_interaction_point(endpoint[:3], 0, .1)
    assert index == 0
    np.testing.assert_allclose(reference[:, 0], [3., 0., .2])
    np.testing.assert_array_equal(endpoint, original)
    assert not np.shares_memory(reference, endpoint)
