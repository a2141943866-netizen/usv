"""Exercise controller callbacks without running the simulator."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace
import time
from collections import deque

import numpy as np
import pytest

from neupan_wamv.pose_history import PoseHistory, stamp_to_ns


def isolated_node():
    source = Path(__file__).parents[1] / 'neupan_wamv/neupan_node.py'
    tree = ast.parse(source.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'NeupanWamvNode')
    node.bases = []
    node.body = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name != '__init__']
    scope = {'np': np, 'math': math, 'time': time, 'stamp_to_ns': stamp_to_ns, 'deque': deque}
    exec('from __future__ import annotations\n' + ast.unparse(node), scope)
    instance = scope['NeupanWamvNode']()
    instance.terminal_approach_radius = 0.0
    instance._terminal_active = False
    instance.target_timeout = instance.target_max_extrapolation = 2.0
    instance.target_assoc_radius = 4.0
    return instance


class Stamp:
    def __init__(self, seconds):
        self.nanoseconds = int(seconds * 1e9)
    def __sub__(self, other):
        return Stamp((self.nanoseconds - other.nanoseconds) / 1e9)


def test_terminal_weights_have_hysteresis_and_preserve_give_way_priority():
    node = isolated_node()
    node.terminal_approach_radius = 6.0
    node.terminal_pose_gain = 4.0
    node.terminal_speed_gain = 2.0
    node._cruise_q_s = np.array([1., 1., .5]).reshape(3, 1)
    node._cruise_p_u = 1.0
    node._anchor_active = False
    node.goal = np.array([[30.], [0.], [0.]])
    node.state = np.array([[25.], [0.], [0.], [0.], [0.], [0.]])
    changes = []
    node.planner = SimpleNamespace(update_adjust_parameters=lambda **kw: changes.append(kw))
    node.update_terminal_weights(give_way=False)
    np.testing.assert_array_equal(changes[-1]['q_s'], [[4.], [4.], [2.]])
    assert changes[-1]['p_u'] == 2.
    assert set(changes[-1]) == {'q_s', 'p_u'}, 'distance settings must remain intact'
    node.state[0] = 23.  # hysteresis retains the mode at 7 m
    node.update_terminal_weights(give_way=False)
    assert len(changes) == 1
    node.update_terminal_weights(give_way=True)
    np.testing.assert_array_equal(changes[-1]['q_s'], node._cruise_q_s)
    assert changes[-1]['p_u'] == 1.
    node.state[0] = 25.
    node.update_terminal_weights(give_way=False)
    node.state[0] = 21.  # outside the release radius
    node.update_terminal_weights(give_way=False)
    assert not node._terminal_active
    node.state[0] = 25.
    node._anchor_active = True
    node.update_terminal_weights(give_way=False)
    assert not node._terminal_active
    node._anchor_active = False
    node.update_terminal_weights(give_way=False)
    node.goal = None
    node.update_terminal_weights(give_way=False)
    assert not node._terminal_active
    np.testing.assert_array_equal(changes[-1]['q_s'], node._cruise_q_s)


def test_stale_odom_never_reaches_planner():
    node = isolated_node()
    node.state = np.array([[0.], [0.], [0.], [1.], [0.], [0.]])
    node.goal_received = True
    node._anchor_active = False
    node.scan_msg = None
    node.fresh_vision_points_world = lambda: None
    node.target_vessels = {}
    node.colregs = None
    node.planner_ref_speed = node._current_ref_speed = 1.8
    node.colregs_slow_speed = 1.
    node._rule_bent = False
    node.goal = np.array([[30.], [0.], [0.]])
    node.last_odom_sec = 0.
    node.last_odom_wall = time.monotonic() - 10.
    node.odom_timeout = 0.5
    node.odom_wall_timeout = 1.0
    node._sensor_stopped = False
    node.require_scan = False
    node.publish_visualization = lambda _: None
    node.check_stall_and_reroute = lambda: None
    node.get_clock = lambda: SimpleNamespace(now=lambda: Stamp(10.))
    node.get_logger = lambda: SimpleNamespace(warn=lambda *a, **kw: None)
    commands = []
    node.send_thrust = lambda left, right, **kw: commands.append([left, right])
    calls = []
    def planner(*args):
        calls.append(args)
        return np.array([[20.], [20.]]), {'arrive': False, 'stop': False}
    node.planner = planner
    node.control_loop()
    assert calls == []
    assert commands[-1] == [0., 0.]


def node_with_pending_scan(cached_points):
    """New lidar data precedes its bracketing odometry; old scan is 50 ms old."""
    node = isolated_node()
    node.state = np.array([[0.], [0.], [0.], [1.], [0.], [0.]])
    node.goal_received = True
    node._anchor_active = False
    node.fresh_vision_points_world = lambda: None
    node.target_vessels = {}
    node.colregs = None
    node.planner_ref_speed = node._current_ref_speed = 1.8
    node.colregs_slow_speed = 1.
    node._rule_bent = False
    node.goal = np.array([[30.], [0.], [0.]])
    node.last_odom_sec = 1.1
    node.last_odom_wall = time.monotonic()
    node.odom_timeout = node.scan_timeout = 0.5
    node.odom_wall_timeout = 1.0
    node._sensor_stopped = False
    node.require_scan = True
    node.pose_max_gap_ns = 200_000_000
    node.pose_history = PoseHistory()
    node.pose_history.add(1_000_000_000, [0, 0, 0], [0, 0, 0, 1])
    node.pose_history.add(1_100_000_000, [0, 0, 0], [0, 0, 0, 1])
    node._scan_stamp_ns = 1_100_000_000
    node._scan_world = cached_points
    node.scan_msg = SimpleNamespace(header=SimpleNamespace(
        stamp=SimpleNamespace(sec=1, nanosec=150_000_000)))
    node.publish_visualization = lambda _: None
    node.check_stall_and_reroute = lambda: None
    node.clock_sec = 1.15
    node.get_clock = lambda: SimpleNamespace(now=lambda: Stamp(node.clock_sec))
    node.get_logger = lambda: SimpleNamespace(warn=lambda *a, **kw: None)
    node.commands = []
    node.send_thrust = lambda left, right, **kw: node.commands.append((left, right, kw))
    node.planner_calls = []
    node.planner_radii_calls = []

    def planner(state, points, velocities, point_groups=None, point_radii=None):
        node.planner_calls.append((state, points, velocities))
        node.planner_radii_calls.append(None if point_radii is None else point_radii.copy())
        return np.array([[20.], [20.]]), {'arrive': False, 'stop': False}

    node.planner = planner
    return node


@pytest.mark.parametrize('cached_points', [None, np.array([[10.], [0.]])])
def test_pending_scan_keeps_fresh_transformed_observation(cached_points):
    node = node_with_pending_scan(cached_points)
    node.control_loop()
    assert len(node.planner_calls) == 1
    assert node.planner_calls[0][1] is cached_points
    assert node.commands[-1] == (20., 20., {})
    assert not node._sensor_stopped
    assert node._scan_stamp_ns == 1_100_000_000


def test_pending_scan_does_not_extend_expired_cache():
    node = node_with_pending_scan(np.array([[10.], [0.]]))
    node.clock_sec = 1.65
    node.last_odom_sec = 1.6
    node.pose_history.add(1_600_000_000, [0, 0, 0], [0, 0, 0, 1])
    node.scan_msg.header.stamp.nanosec = 650_000_000
    node.control_loop()
    assert not node.planner_calls
    assert node.commands[-1] == (0., 0., {'emergency': True})
    assert node._sensor_stopped


def test_new_scan_replaces_cache_when_bracketing_pose_arrives():
    node = node_with_pending_scan(np.array([[10.], [0.]]))
    node.control_loop()
    new_points = np.array([[20.], [-1.]])
    conversions = []

    def convert(msg, pose):
        conversions.append((msg, pose))
        return new_points

    node.scan_to_points = convert
    node.clock_sec = node.last_odom_sec = 1.2
    node.pose_history.add(1_200_000_000, [0.2, 0, 0], [0, 0, 0, 1])
    node.control_loop()
    assert len(conversions) == 1
    assert conversions[0][1].stamp_ns == 1_150_000_000
    assert node._scan_stamp_ns == 1_150_000_000
    assert node.planner_calls[-1][1] is new_points
    assert node.commands[-1] == (20., 20., {})


@pytest.mark.parametrize('feedback_sec', [100, -1])
def test_old_epoch_or_expired_feedback_cannot_restore_thrust(feedback_sec):
    node = isolated_node()
    node.odom_timeout = .5
    node.get_clock = lambda: SimpleNamespace(now=lambda: Stamp(.2))
    node._last_applied_stamp_ns = None
    node._last_thrust = np.zeros(2)
    node._last_thrust_ns = 100_000_000
    applied = []
    node.planner = SimpleNamespace(set_applied_control=lambda thrust: applied.append(thrust))
    node.applied_thrust_callback(SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=feedback_sec, nanosec=0)),
        vector=SimpleNamespace(x=200., y=200.)))
    assert not applied
    np.testing.assert_array_equal(node._last_thrust, [0., 0.])
    assert node._last_thrust_ns == 100_000_000


def test_repeated_feedback_does_not_restart_slew_interval():
    node = isolated_node()
    node.odom_timeout = .5
    node.get_clock = lambda: SimpleNamespace(now=lambda: Stamp(.2))
    node._last_applied_stamp_ns = 100_000_000
    node._last_thrust = np.array([50., 50.])
    node._last_thrust_ns = 100_000_000
    applied = []
    node.planner = SimpleNamespace(set_applied_control=lambda thrust: applied.append(thrust))
    node.applied_thrust_callback(SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=190_000_000)),
        vector=SimpleNamespace(x=50., y=50.)))
    assert len(applied) == 1
    assert node._last_applied_stamp_ns == 190_000_000
    assert node._last_thrust_ns == 100_000_000


def test_scan_ahead_of_odom_is_not_lost_when_next_scan_arrives():
    node = node_with_pending_scan(None)
    node._scan_stamp_ns = None
    first = node.scan_msg
    node.pending_scans = deque([first], maxlen=10)
    node.control_loop()
    assert not node.planner_calls
    # At the next control tick the newest scan is still ahead of odometry,
    # but the preceding scan now has a bracket and must become usable.
    node.clock_sec = node.last_odom_sec = 1.2
    node.pose_history.add(1_200_000_000, [.2,0,0], [0,0,0,1])
    newer = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=250_000_000)))
    node.scan_msg = newer
    node.pending_scans.append(newer)
    node.scan_to_points = lambda msg, pose: np.array([[12.], [0.]])
    node.planner.reset = lambda: None
    node.control_loop()
    assert node._scan_stamp_ns == 1_150_000_000
    assert len(node.planner_calls) == 1
