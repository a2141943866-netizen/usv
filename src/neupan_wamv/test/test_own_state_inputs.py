"""Reject bad own-state input before it refreshes the controller's lease."""
import ast
import math
from pathlib import Path
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from neupan_wamv.pose_history import PoseHistory, stamp_to_ns


def controller():
    source = Path(__file__).parents[1]/'neupan_wamv/neupan_node.py'
    tree = ast.parse(source.read_text())
    definition = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                      and n.name == 'NeupanWamvNode')
    definition.bases = []
    definition.body = [n for n in definition.body if isinstance(n, ast.FunctionDef)
                       and n.name != '__init__']
    yaw = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
               and n.name == 'yaw_from_quaternion')
    module = ast.Module(body=[yaw, definition], type_ignores=[])
    scope = {'np': np, 'math': math, 'time': time, 'stamp_to_ns': stamp_to_ns}
    exec('from __future__ import annotations\n'+ast.unparse(module), scope)
    node = scope['NeupanWamvNode']()
    node.clock_ns = 10_000_000_000
    node.get_clock = lambda: NS(now=lambda: NS(nanoseconds=node.clock_ns))
    node.warnings = []
    node.get_logger = lambda: NS(warn=lambda *a, **k: node.warnings.append(a),
                                 info=lambda *a, **k: None)
    node.map_frame, node.base_frame = 'map', 'wamv/base_link'
    node.odom_timeout = .5
    node.last_odom_sec, node.last_odom_wall = 9.9, 5.
    node.pose_history = PoseHistory()
    node.pose_history.add(9_900_000_000, [1, 2, 3], [0, 0, 0, 1])
    node.state = np.array([[1.], [2.], [0.], [0.], [0.], [0.]])
    node.require_goal = False
    node.publish_tf = True
    node.transforms = []
    node.broadcast_tf = node.transforms.append
    node.reset_calls = []
    node.on_world_reset = lambda: node.reset_calls.append(True)
    node.goal = np.array([[30.], [0.], [0.]])
    node.goal_received = True
    node._anchor_active, node._rule_bent = True, True
    node._rule_bent_target, node._last_rule_bend_ns = 'target', 123
    node.goals = []
    node._set_goal = lambda goal: node.goals.append(goal)
    return node


def odometry():
    return NS(header=NS(stamp=NS(sec=10, nanosec=0), frame_id='map'),
              child_frame_id='wamv/base_link',
              pose=NS(pose=NS(position=NS(x=4., y=5., z=0.),
                              orientation=NS(x=0., y=0., z=0., w=1.))),
              twist=NS(twist=NS(linear=NS(x=.5, y=.1, z=0.),
                                angular=NS(x=0., y=0., z=.2))))


@pytest.mark.parametrize('field,value', [
    ('frame', 'odom'), ('frame', ''), ('child', 'other'), ('child', ''),
    ('x', np.nan), ('u', np.inf), ('r', np.nan), ('roll_rate', np.inf),
    ('q', 0.), ('q', np.nan), ('stamp', -1), ('stamp', 10_100_000_000),
    ('stamp', 9_000_000_000), ('nanosec', 1_000_000_000),
])
def test_invalid_odometry_preserves_last_valid_state_and_freshness(field, value):
    node, msg = controller(), odometry()
    if field == 'frame': msg.header.frame_id = value
    elif field == 'child': msg.child_frame_id = value
    elif field == 'x': msg.pose.pose.position.x = value
    elif field == 'u': msg.twist.twist.linear.x = value
    elif field == 'r': msg.twist.twist.angular.z = value
    elif field == 'roll_rate': msg.twist.twist.angular.x = value
    elif field == 'q': msg.pose.pose.orientation.w = value
    elif field == 'nanosec': msg.header.stamp.nanosec = value
    elif field == 'stamp':
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(value, 1_000_000_000)
    state = node.state.copy()
    node.odom_callback(msg)
    np.testing.assert_array_equal(node.state, state)
    assert node.last_odom_sec == 9.9 and node.last_odom_wall == 5.
    assert node.pose_history.latest_stamp_ns == 9_900_000_000
    assert not node.transforms and not node.reset_calls
    assert node.warnings


def test_valid_scaled_quaternion_is_normalized_for_state_history_and_tf_without_mutation():
    node, msg = controller(), odometry()
    msg.pose.pose.orientation.z = math.sqrt(2)
    msg.pose.pose.orientation.w = math.sqrt(2)
    node.odom_callback(msg)
    np.testing.assert_allclose(node.state[:, 0], [4., 5., math.pi/2, .5, .1, .2])
    assert node.last_odom_sec == 10. and node.last_odom_wall > 5.
    np.testing.assert_allclose(node.pose_history.lookup(10_000_000_000).rotation[:2, 0], [0, 1], atol=1e-12)
    q = node.transforms[-1].pose.pose.orientation
    np.testing.assert_allclose([q.z, q.w], [math.sqrt(.5)]*2)
    assert msg.pose.pose.orientation.z == math.sqrt(2), 'Do not mutate a received message'


def test_valid_odometry_after_clock_reset_still_resets_the_world_state():
    node, msg = controller(), odometry()
    node.clock_ns = 100_000_000
    msg.header.stamp.sec, msg.header.stamp.nanosec = 0, 100_000_000
    node.odom_callback(msg)
    assert node.reset_calls == [True]
    assert node.last_odom_sec == .1


@pytest.mark.parametrize('stamp_ns', [9_800_000_000, 9_900_000_000])
def test_late_or_duplicate_odom_is_not_a_clock_reset_and_cannot_renew_state(stamp_ns):
    node, msg = controller(), odometry()
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp_ns, 1_000_000_000)
    state = node.state.copy()
    node.odom_callback(msg)
    np.testing.assert_array_equal(node.state, state)
    assert node.last_odom_sec == 9.9 and node.last_odom_wall == 5.
    assert not node.reset_calls and not node.transforms


def test_first_odometry_at_zero_is_valid():
    node, msg = controller(), odometry()
    node.clock_ns = 0
    node.last_odom_sec = None
    msg.header.stamp.sec, msg.header.stamp.nanosec = 0, 0
    node.odom_callback(msg)
    assert node.last_odom_sec == 0.
    assert not node.reset_calls
    np.testing.assert_array_equal(node.state[:2, 0], [4., 5.])


def goal_message():
    msg = odometry()
    return NS(header=msg.header, pose=msg.pose.pose)


@pytest.mark.parametrize('field,value', [
    ('frame', 'odom'), ('frame', ''), ('x', np.nan), ('z', np.inf),
    ('q', 0.), ('q', np.nan),
])
def test_invalid_goal_preserves_active_goal_and_detour(field, value):
    node, msg = controller(), goal_message()
    if field == 'frame': msg.header.frame_id = value
    elif field == 'x': msg.pose.position.x = value
    elif field == 'z': msg.pose.position.z = value
    elif field == 'q': msg.pose.orientation.w = value
    node.goal_callback(msg)
    assert not node.goals
    assert node._anchor_active and node._rule_bent
    assert (node._rule_bent_target, node._last_rule_bend_ns) == ('target', 123)
    assert node.warnings


def test_valid_goal_normalizes_orientation_and_replaces_anchor_and_detour():
    node, msg = controller(), goal_message()
    msg.pose.orientation.z, msg.pose.orientation.w = math.sqrt(2), math.sqrt(2)
    node.goal_callback(msg)
    np.testing.assert_allclose(node.goals[-1][:, 0], [4., 5., math.pi/2])
    assert not node._anchor_active and not node._rule_bent
    assert node._rule_bent_target is None and node._last_rule_bend_ns is None
