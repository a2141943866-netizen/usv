"""Failure/recovery and target timing at the real controller callback seam."""
import math
import time
from collections import deque
from types import SimpleNamespace as NS

import numpy as np
import pytest

from neupan_wamv.colregs import ColregsLayer, TargetVessel
from test_control_regressions import node_with_pending_scan, Stamp
from test_vision_memory import memory_node, cloud


def control_node():
    node = node_with_pending_scan(None)
    node.enable_vision_fusion = True
    node.require_vision = True
    node.vision_timeout = 1.
    node.vision_wall_timeout = 2.
    node.vision_loss_action = 'stop'
    node.vision_loss_slow_speed = .6
    node._vision_stamp_ns = None
    node._vision_wall = None
    node.reset_calls = []
    node.planner.reset = lambda: node.reset_calls.append(True)
    node.get_logger = lambda: NS(warn=lambda *a, **k: None, info=lambda *a, **k: None)
    node.scan_msg = None
    node.pending_scans = deque()
    node.target_timeout = node.target_max_extrapolation = 2.
    node.target_assoc_radius = 4.
    node.rule_switch_margin = 2.
    node.rule_switch_cooldown = 3.
    node.rule_switch_urgent_tcpa = 2.
    node._rule_bent_target = node._last_rule_bend_ns = None
    node.speed_changes = []
    node.planner.set_reference_speed = node.speed_changes.append
    return node


def test_vision_loss_blocks_planning_and_resets_only_once_on_recovery():
    node = control_node()
    node.control_loop()
    node.control_loop()
    assert not node.planner_calls, 'fresh empty laser cannot replace required vision'
    assert not node.reset_calls, 'persistent failure must not reset every tick'
    assert node.commands[-1][2].get('emergency')
    node._vision_stamp_ns = int(node.clock_sec*1e9)
    node._vision_wall = time.monotonic()
    node.control_loop()
    node.control_loop()
    assert len(node.planner_calls) == 2
    assert len(node.reset_calls) == 1


def test_vision_slow_cap_survives_cruise_and_terminal_weight_logic():
    node = control_node()
    node.vision_loss_action = 'slow'
    node.control_loop()
    assert len(node.planner_calls) == 1
    assert node._current_ref_speed == .6
    assert node.speed_changes[-1] == .6


def test_empty_accepted_cloud_is_healthy_but_repeated_stamp_cannot_renew_wall_clock():
    node = memory_node()
    node.require_vision = True
    node.vision_timeout, node.vision_wall_timeout = 1., 2.
    node._vision_stamp_ns = node._vision_wall = None
    node.vision_callback(cloud(np.empty((0, 3)), []))
    node.fresh_vision_points_world()
    assert node.vision_is_healthy(19_000_000_000)
    node._vision_wall = time.monotonic()-3
    node.vision_callback(cloud(np.empty((0, 3)), []))
    node.fresh_vision_points_world()
    assert not node.vision_is_healthy(19_000_000_000)


def target_message(stamp, x=20., y=0., vx=1., vy=0., frame='map'):
    sec = math.floor(stamp)
    return NS(header=NS(stamp=NS(sec=sec, nanosec=round((stamp-sec)*1e9)), frame_id=frame),
        pose=NS(pose=NS(position=NS(x=x, y=y, z=0.), orientation=NS(x=0., y=0., z=0., w=1.))),
        twist=NS(twist=NS(linear=NS(x=vx, y=vy, z=0.))))


def test_target_callback_rejects_bad_frames_old_future_and_nonfinite_messages():
    node = control_node()
    node.map_frame = 'map'
    node._TargetVessel = TargetVessel
    node.clock_sec = 10.
    node.target_odom_callback(target_message(9.), 'a')
    accepted = node.target_vessels['a']
    for msg in [target_message(8.9), target_message(11.), target_message(9.1, x=np.nan),
                target_message(9.1, frame='odom'), target_message(9., x=99.)]:
        node.target_odom_callback(msg, 'a')
        assert node.target_vessels['a'] is accepted
    np.testing.assert_array_equal(accepted.p[:, 0], [20., 0.])


def test_target_alignment_preserves_raw_measurement_and_advances_sensor_point():
    from neupan_wamv.tracking import align_targets, associate_points
    target = TargetVessel(20., 0., 1., 0., 'a')
    target.stamp_ns = 8_500_000_000
    aligned = align_targets({'a': target}, 10_000_000_000, 10_000_000_000, 2., 2.)
    np.testing.assert_allclose(aligned['a'].p[:, 0], [21.5, 0.])
    np.testing.assert_array_equal(target.p[:, 0], [20., 0.])
    points, velocity, groups = associate_points(np.array([[20., 20.], [0., 0.]]),
        np.array([8_500_000_000]*2), np.array([False, True]), {'a': target},
        10_000_000_000, 10_000_000_000, 2., 2., 4., np.zeros((6, 1)))
    np.testing.assert_allclose(points, [[21.5, 20.], [0., 0.]])
    np.testing.assert_array_equal(velocity, [[1., 0.], [0., 0.]])
    assert groups.tolist() == [0, -1]


@pytest.mark.parametrize('equal', [False, True])
def test_overlapping_target_association_is_order_invariant(equal):
    from neupan_wamv.tracking import associate_points
    a = TargetVessel(0., 0., 1., 0., 'a')
    b = TargetVessel(2. if equal else 3., 0., -2., 0., 'b')
    a.stamp_ns = b.stamp_ns = 10_000_000_000
    results = []
    for targets in ({'a': a, 'b': b}, {'b': b, 'a': a}):
        results.append(associate_points(np.array([[1.], [0.]]), np.array([10_000_000_000]),
            np.array([False]), targets, 10_000_000_000, 10_000_000_000, 2., 2., 4., np.zeros((6, 1)))[1])
    np.testing.assert_array_equal(*results)
    np.testing.assert_array_equal(results[0][:, 0], [-2. if equal else 1., 0.])


def test_detour_changes_identity_immediately_when_original_target_clears():
    node = control_node()
    node.colregs = ColregsLayer()
    node.goal = np.array([[100.], [0.], [0.]])
    node.detours = []
    node._bend_path_starboard = lambda tgt: node.detours.append(tgt.name)
    a, b = TargetVessel(20., 0., -1., 0., 'a'), TargetVessel(30., 0., -1., 0., 'b')
    node.update_rule_detour({'a': a, 'b': b}, [('a','head_on','give_way'), ('b','head_on','give_way')], 10_000_000_000)
    node.update_rule_detour({'b': b}, [('b','head_on','give_way')], 10_100_000_000)
    assert node.detours == ['a', 'b']
    assert node._rule_bent_target == 'b'


def test_detour_hysteresis_cooldown_and_urgent_bypass():
    node = control_node()
    node.colregs = ColregsLayer()
    node.goal = np.array([[100.], [0.], [0.]])
    node.detours = []
    node._bend_path_starboard = lambda tgt: node.detours.append(tgt.name)
    a, b = TargetVessel(20., 0., -1., 0., 'a'), TargetVessel(30., 0., -1., 0., 'b')
    infos = [('a','head_on','give_way'), ('b','head_on','give_way')]
    node.update_rule_detour({'a': a, 'b': b}, infos, 10_000_000_000)
    b.p[0, 0] = 18.
    node.update_rule_detour({'a': a, 'b': b}, infos, 10_100_000_000)
    assert node.detours == ['a']
    node.update_rule_detour({'a': a, 'b': b}, infos, 13_100_000_000)
    assert node.detours == ['a', 'b']
    a.p[0, 0] = 3.
    node.update_rule_detour({'a': a, 'b': b}, infos, 13_200_000_000)
    assert node.detours == ['a', 'b', 'a'], 'urgent threat must bypass ordinary cooldown'


def test_aligned_target_and_sensor_points_share_own_odometry_epoch():
    from neupan_wamv.tracking import align_targets, associate_points
    target = TargetVessel(20., 0., 1., 0., 'a')
    target.stamp_ns = 10_100_000_000  # already received, newer than own measured pose
    aligned = align_targets({'a': target}, 10_000_000_000, 10_150_000_000, 2., 2.)
    np.testing.assert_allclose(aligned['a'].p[:, 0], [19.9, 0.])
    points, velocity, _ = associate_points(np.array([[19.8], [0.]]),
        np.array([9_900_000_000]), np.array([False]), {'a': target},
        10_000_000_000, 10_150_000_000, 2., 2., 4., np.zeros((6, 1)))
    np.testing.assert_allclose(points, [[19.9], [0.]])
    np.testing.assert_array_equal(velocity, [[1.], [0.]])


def test_target_projection_rejects_expired_and_overlong_extrapolation():
    from neupan_wamv.tracking import align_targets
    target = TargetVessel(20., 0., 1., 0., 'a')
    target.stamp_ns = 8_500_000_000
    assert not align_targets({'a': target}, 10_000_000_000, 10_000_000_000, 2., .5)
    assert not align_targets({'a': target}, 11_000_000_000, 11_000_000_000, 2., 2.)


def test_zero_target_quaternion_does_not_replace_valid_track():
    node = control_node()
    node.map_frame = 'map'
    node.clock_sec = 10.
    node.target_odom_callback(target_message(9.), 'a')
    accepted = node.target_vessels['a']
    bad = target_message(9.1)
    bad.pose.pose.orientation.w = 0.
    node.target_odom_callback(bad, 'a')
    assert node.target_vessels['a'] is accepted


def test_grouped_virtual_points_preserve_target_provenance():
    layer = ColregsLayer()
    state = np.array([[0.], [0.], [0.], [1.], [0.], [0.]])
    targets = [TargetVessel(20., 0., -1., 0., 'a'), TargetVessel(25., 2., -1., 0., 'b')]
    points, velocity, infos, groups = layer.virtual_points(state, targets, return_groups=True)
    assert len(groups) == points.shape[1] == velocity.shape[1]
    assert set(groups) == {'a', 'b'}
    np.testing.assert_array_equal(velocity[0], -np.ones(len(groups)))


def test_known_static_surface_samples_receive_class_extent_only():
    node = node_with_pending_scan(None)
    node.vision_static_object_radius = .3
    node.vision_static_position_padding = .05
    node.fresh_vision_points_world = lambda: np.array([[12., 12.], [2.5, 2.5]])
    node._vision_static_mask = np.array([True, False])
    node._vision_point_stamps_ns = np.array([1_100_000_000]*2)
    node.control_loop()
    np.testing.assert_allclose(node.planner_radii_calls[-1], [.65, 0.])
