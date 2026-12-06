"""Public planner results must describe the current call, including skipped solves."""
import numpy as np
import torch

from neupan.blocks import ObsPointNet
from test_optimizer_regressions import make_planner


def goal_state():
    return np.array([10., 0., 0., 0., 0., 0.]).reshape(6, 1)


def assert_no_current_plan(planner, info):
    assert info['optimized'] is False
    assert info['stop'] is False
    assert planner.opt_trajectory == [] and planner.ref_trajectory == []
    for key in ('state_tensor', 'vel_tensor', 'distance_tensor',
                'ref_state_tensor', 'ref_speed_tensor'):
        assert info[key] is None
    assert info['left_thrust'] == info['right_thrust'] == 0.
    assert planner.dune_points is None and planner.nrmp_points is None
    assert np.isinf(planner.min_distance)


def test_first_call_already_at_goal_has_empty_readable_trajectory_properties():
    planner = make_planner()
    goal = goal_state()
    planner.update_initial_path_from_goal(goal[:3], goal[:3].copy())
    action, info = planner(goal, None)
    assert info['arrive']
    np.testing.assert_array_equal(action, np.zeros((2, 1)))
    assert_no_current_plan(planner, info)


def test_stop_then_arrival_never_reports_previous_thrust_or_obstacle_cache(tmp_path):
    model = ObsPointNet(2, 4)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.MLP[-2].bias.fill_(.1)
    checkpoint = tmp_path/'constant_dual.pth'
    torch.save(model.state_dict(), checkpoint)
    planner = make_planner(checkpoint=checkpoint)
    state = np.zeros((6, 1))
    action, _ = planner(state, None)
    assert np.any(np.abs(action) > 1.)
    action, stopped = planner(state, np.zeros((2, 1)))
    assert stopped['stop'] and float(planner.min_distance) < 0
    np.testing.assert_array_equal(action, np.zeros((2, 1)))
    assert stopped['left_thrust'] == stopped['right_thrust'] == 0.
    planner.ipath.point_index = len(planner.ipath.cur_curve)-1
    action, arrived = planner(goal_state(), None)
    assert arrived['arrive']
    assert_no_current_plan(planner, arrived)


def test_goal_reset_discards_plan_results_but_retains_actual_actuator_feedback():
    planner = make_planner()
    _, previous = planner(np.zeros((6, 1)), None)
    assert previous['opt_state_list']
    planner.set_applied_control([14., -6.])
    planner.reset()
    assert_no_current_plan(planner, planner.info)
    assert not planner.info['arrive']
    assert previous['opt_state_list'], 'a saved result is not mutated by later reset'
    np.testing.assert_array_equal(planner.robot.previous_control, [[14.], [-6.]])


def test_drift_after_arrival_produces_a_fresh_plan_without_mutating_old_results():
    planner = make_planner()
    _, previous = planner(np.zeros((6, 1)), None)
    planner.ipath.point_index = len(planner.ipath.cur_curve)-1
    _, arrived = planner(goal_state(), None)
    assert arrived['arrive'] and not previous['arrive']
    planner.set_applied_control([14., -6.])
    drifted = np.array([8., 0., 0., 0., 0., 0.]).reshape(6, 1)
    _, recovering = planner(drifted, None)
    assert recovering['optimized'] and not recovering['arrive']
    assert arrived['arrive'] and arrived['opt_state_list'] == []
    np.testing.assert_allclose(recovering['opt_state_list'][0], drifted, atol=1e-5)
    np.testing.assert_array_equal(planner.robot.previous_control, [[14.], [-6.]])
