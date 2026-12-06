"""Regression tests for the planner bugs found during the WAM-V review."""
from pathlib import Path
import importlib.util
import os
import subprocess
import sys
import zipfile

import numpy as np
import pytest
import torch

from neupan import neupan
from neupan.blocks import InitialPath, ObsPointNet
from neupan.robot import robot

ROOT = Path(__file__).resolve().parents[1]


def make_planner(*, q_s=1.0, checkpoint=None, receding=6):
    return neupan(
        receding=receding, step_time=0.1, ref_speed=1.8,
        robot_kwargs=dict(kinematics='usv', length=3.0, width=2.0,
                          max_speed=[4.0, 2.0], max_thrust=[250.0, 250.0],
                          max_thrust_rate=[500.0, 500.0]),
        ipath_kwargs=dict(waypoints=[[0, 0, 0], [10, 0, 0]], arrive_threshold=0.1),
        pan_kwargs=dict(iter_num=2, nrmp_max_num=3 if checkpoint else 0,
                        dune_max_num=10, dune_checkpoint=str(checkpoint) if checkpoint else None),
        adjust_kwargs=dict(q_s=q_s), train_kwargs={},
    )


@pytest.mark.parametrize('receding', [1, 6])
def test_first_thrust_step_uses_actual_applied_control_and_survives_goal_reset(receding):
    planner = make_planner(receding=receding)
    # This can differ from the previous optimization after a safety override.
    planner.set_applied_control([180.0, 180.0])
    planner.reset()
    state = np.zeros((6, 1))
    action, _ = planner(state, None)
    assert np.max(np.abs(action - 180.0)) <= 50.001
    planner.set_applied_control([0.0, 0.0])
    action, _ = planner(state, None)
    assert np.max(np.abs(action)) <= 50.001
    # Merely solving must not overwrite the actuator feedback.
    np.testing.assert_array_equal(planner.robot.previous_control, np.zeros((2, 1)))


@pytest.mark.parametrize('speed', [1.2, 1.8, 2.0])
def test_terminal_reference_stops_for_interpolation_and_index_steps(speed):
    planner = make_planner(receding=20)
    path = [np.array([i * .18, 0., 0., 1.]).reshape(4, 1) for i in range(19)]
    planner.set_initial_path(path)
    planner.ipath.point_index = 8
    state = np.array([1.44, 0, 0, 1.2, 0, 0]).reshape(6, 1)
    _, _, references, speeds = planner.ipath.generate_nom_ref_state(
        state, np.zeros((2, 20)), speed)
    at_end = np.isclose(references[0, 1:], 3.24)
    assert at_end.any()
    assert np.all(speeds[at_end] == 0.0)
    assert np.all(speeds[~at_end] == speed)


def test_arrival_status_clears_when_boat_drifts_away_without_goal_reset():
    planner = make_planner()
    planner(np.zeros((6, 1)), None)
    planner.ipath.point_index = len(planner.ipath.cur_curve) - 1
    at_goal = np.array([10., 0., 0., 0., 0., 0.]).reshape(6, 1)
    for drift in ([10., 3., 0., 0., 0., 0.], [8., 0., 0., 0., 0., 0.]):
        action, info = planner(at_goal, None)
        assert info['arrive']
        np.testing.assert_array_equal(action, [[0.], [0.]])
        planner.set_applied_control([14., -6.])
        state = np.asarray(drift).reshape(6, 1)
        _, info = planner(state, None)
        assert not info['arrive'], 'historical arrival must not suppress recovery control'
        np.testing.assert_array_equal(planner.robot.previous_control, [[14.], [-6.]])
        np.testing.assert_allclose(info['opt_state_list'][0][:2], state[:2], atol=1e-5)


@pytest.mark.parametrize('velocity', [[1.2, 0., 0.], [0., .5, 0.], [0., 0., .5]])
def test_usv_entering_goal_while_moving_keeps_terminal_control_active(velocity):
    planner = make_planner()
    planner(np.zeros((6, 1)), None)
    planner.ipath.point_index = len(planner.ipath.cur_curve) - 1
    state = np.array([10., 0., 0., *velocity]).reshape(6, 1)
    action, info = planner(state, None)
    assert not info['arrive'], 'position alone must not switch off terminal MPC'
    np.testing.assert_allclose(info['opt_state_list'][0][3:], state[3:], atol=1e-5)
    if velocity[0] > 0:
        assert float(action.sum()) < 0, 'a moving boat at the endpoint needs braking'
    state[3:] = 0
    _, info = planner(state, None)
    assert info['arrive']


def test_parameter_updates_preserve_omitted_values_and_q_dimension():
    planner = make_planner()
    planner.update_adjust_parameters(q_s=.5)
    planner.update_adjust_parameters(eta=11.)
    assert planner.pan.nrmp_layer.q_s.item() == .5
    assert planner.pan.nrmp_layer.eta.item() == 11.
    # An actual solve catches parameter-list/dimension mismatches.
    planner(np.zeros((6, 1)), None)
    vector = make_planner(q_s=[1., 1., .5])
    vector.update_adjust_parameters(p_u=2.)
    vector.update_adjust_parameters(q_s=torch.tensor([.5, .6, .1]))
    assert vector.pan.nrmp_layer.q_s.shape == (3, 1)
    vector(np.zeros((6, 1)), None)
    with pytest.raises(ValueError):
        vector.update_adjust_parameters(q_s=.5)


@pytest.mark.parametrize('offset', [[1., 0., 0.], [.3, -.2, .7]])
def test_scan_velocity_api_has_same_extrinsic_as_scan_api(offset):
    planner = make_planner()
    state = np.array([3., 2., .4]).reshape(3, 1)
    scan = dict(ranges=[2., 3., 4.], angle_min=-.2, angle_max=.2,
                range_min=.1, range_max=10., velocity=np.array([[1., 2., 3.], [4., 5., 6.]]))
    positions = planner.scan_to_point(state, scan, scan_offset=offset)
    dynamic_positions, velocities = planner.scan_to_point_velocity(state, scan, scan_offset=offset)
    np.testing.assert_allclose(dynamic_positions, positions)
    np.testing.assert_array_equal(velocities, scan['velocity'])


def test_empty_observation_and_reset_clear_cached_distance(tmp_path):
    checkpoint = tmp_path / 'constant_dual.pth'
    model = ObsPointNet(2, 4)
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.MLP[-2].bias.fill_(.1)
    torch.save(model.state_dict(), checkpoint)
    planner = make_planner(checkpoint=checkpoint)
    state = np.zeros((6, 1))
    _, info = planner(state, np.zeros((2, 1)))
    assert info['stop'] and float(planner.min_distance) < 0
    for empty in [None, np.empty((2, 0))]:
        _, info = planner(state, empty)
        assert not info['stop']
        assert np.isinf(planner.min_distance)
        assert planner.pan.dune_points is None
        assert planner.pan.nrmp_points is None
    planner(state, np.zeros((2, 1)))
    planner.reset()
    assert np.isinf(planner.min_distance)
    assert planner.pan.current_nom_values[0] is None


def make_offset_robot(**kwargs):
    return robot(kinematics='usv', length=3., width=2., mass=160., inertia_z=470.,
                 center_of_mass_x=-.25, center_of_mass_y=.03, **kwargs)


def test_offset_mass_matrix_and_free_body_energy():
    hull = make_offset_robot(added_mass=[0., 0., 0.], quad_damping=[0., 0., 0.])
    expected = np.array([[160., 0., -4.8], [0., 160., -40.],
                         [-4.8, -40., 470. + 160.*(.25**2 + .03**2)]])
    np.testing.assert_allclose(hull.mass_matrix, expected)
    state = np.array([0., 0., .7, 1.3, -.4, .2]).reshape(6, 1)
    f, _, _ = hull.usv_dynamics_np(state, np.zeros((2, 1)))
    assert abs((state[3:].T @ expected @ f[3:]).item()) < 1e-10
    # Pure yaw torque at zero velocity also accelerates the offset origin.
    f, _, _ = hull.usv_dynamics_np(np.zeros((6, 1)), np.array([[-10.], [10.]]))
    np.testing.assert_allclose(expected @ f[3:], [[0.], [0.], [20.*hull.thruster_arm]], atol=1e-12)
    assert abs(f[4, 0]) > 1e-4


def test_offset_dynamics_jacobians_match_finite_difference():
    hull = make_offset_robot()
    state = np.array([0., 0., .7, 1.3, -.4, .2]).reshape(6, 1)
    thrust = np.array([[30.], [-20.]])
    _, jacobian, control_jacobian = hull.usv_dynamics_np(state, thrust)
    eps = 1e-6
    numeric_j = np.column_stack([
        ((hull.usv_dynamics_np(state + np.eye(6)[:, i:i+1]*eps, thrust)[0]
         -hull.usv_dynamics_np(state - np.eye(6)[:, i:i+1]*eps, thrust)[0])/(2*eps)).ravel()
        for i in range(6)])
    numeric_u = np.column_stack([
        ((hull.usv_dynamics_np(state, thrust + np.eye(2)[:, i:i+1]*eps)[0]
         -hull.usv_dynamics_np(state, thrust - np.eye(2)[:, i:i+1]*eps)[0])/(2*eps)).ravel()
        for i in range(2)])
    np.testing.assert_allclose(jacobian, numeric_j, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(control_jacobian, numeric_u, rtol=1e-6, atol=1e-8)


def test_zero_offset_preserves_diagonal_model_and_aggregated_inertia_reference():
    hull = robot(kinematics='usv', length=3., width=2.)
    state = np.array([0., 0., .4, 1.1, -.3, .2]).reshape(6, 1)
    thrust = np.array([[25.], [30.]])
    f, _, _ = hull.usv_dynamics_np(state, thrust)
    u, v, r = state[3:, 0]
    expected = [
        (55. + hull.m22*v*r + hull.quad_damping[0]*abs(u)*u)/hull.m11,
        (-hull.m11*u*r + hull.quad_damping[1]*abs(v)*v)/hull.m22,
        (hull.thruster_arm*5. - (hull.m22-hull.m11)*u*v
         + hull.quad_damping[2]*abs(r)*r)/hull.m33,
    ]
    np.testing.assert_allclose(f[3:, 0], expected)
    vessel = robot(kinematics='usv', length=3., width=2., mass=162.2,
                   inertia_z=541.7327366435514,
                   center_of_mass_x=-.7008952651048088,
                   center_of_mass_y=-.00012330456226879722)
    assert vessel.m33 + vessel.added_mass[2] == pytest.approx(621.4141659128791)


def test_offline_collision_check_catches_bow_and_between_step_contact():
    spec = importlib.util.spec_from_file_location('offline_wamv', ROOT / 'example/wamv/test_usv3dof.py')
    offline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(offline)
    vertices = np.array([[-1., 2., 2., -1.], [-1., -1., 1., 1.]])
    start = np.zeros((6, 1))
    assert offline.hull_clearance(start, np.array([[1.8], [0.]]), vertices) < 0
    end = start.copy()
    end[0] = 5.
    obstacle = np.array([[3.], [0.]])
    assert offline.hull_clearance(start, obstacle, vertices) > 0
    assert offline.hull_clearance(end, obstacle, vertices) > 0
    assert offline.swept_hull_clearance(start, end, obstacle, vertices) < 0


def test_wheel_contains_importable_neupan_package(tmp_path):
    subprocess.run([sys.executable, '-m', 'pip', 'wheel', str(ROOT), '--no-deps',
                    '--no-build-isolation', '--wheel-dir', str(tmp_path)], check=True,
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    wheel = next(tmp_path.glob('neupan-*.whl'))
    with zipfile.ZipFile(wheel) as archive:
        assert 'neupan/__init__.py' in archive.namelist()
        assert 'neupan/robot/robot.py' in archive.namelist()
    target = tmp_path / 'installed'
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--target',
                    str(target), str(wheel)], check=True, stdout=subprocess.PIPE,
                   stderr=subprocess.STDOUT, text=True)
    env = dict(os.environ, PYTHONPATH=str(target))
    result = subprocess.run([sys.executable, '-c',
                             'from neupan import neupan; import neupan as p; print(p.__file__)'],
                            check=True, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert str(target) in result.stdout
