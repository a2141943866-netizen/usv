"""Physical target bodies must reach the controller's real planner call."""
import math
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from neupan_wamv.colregs import ColregsLayer, TargetVessel
from test_control_regressions import node_with_pending_scan


def capture_node(radius=2.155, padding=.05, scan=None):
    node = node_with_pending_scan(scan)
    node.target_footprint_radius = radius
    node.target_footprint_padding = padding
    node.captured = []

    def planner(state, points, velocities, **metadata):
        node.captured.append((points, velocities, metadata))
        return np.array([[0.], [0.]]), {'arrive': False, 'stop': False}

    node.planner = planner
    target = TargetVessel(20., 0., 1., 0., 'a')
    target.stamp_ns = 1_000_000_000
    node.target_vessels = {'a': target}
    return node


def test_fresh_target_has_a_physical_disk_without_detection_or_rule_activation():
    node = capture_node()
    node.control_loop()
    points, velocity, metadata = node.captured[-1]
    assert points is not None, 'A tracked solid vessel cannot become an empty obstacle set'
    np.testing.assert_allclose(points, [[20.1], [0.]])
    np.testing.assert_array_equal(velocity, [[1.], [0.]])
    np.testing.assert_allclose(metadata['point_radii'], [2.205])
    np.testing.assert_array_equal(metadata['point_groups'], [0])
    np.testing.assert_array_equal(node.target_vessels['a'].p[:, 0], [20., 0.])


def test_body_and_rule_points_do_not_compete_for_the_same_group_representative():
    node = capture_node()
    node.colregs = ColregsLayer()
    node.control_loop()
    points, velocity, metadata = node.captured[-1]
    body = np.asarray(metadata['point_radii']) > 0
    assert body.sum() == 1
    assert set(metadata['point_groups'][body]) == {0}
    assert set(metadata['point_groups'][~body]) == {1}
    np.testing.assert_allclose(points[:, body], [[20.1], [0.]])
    assert velocity.shape == points.shape


def test_expired_tracks_have_no_disk_and_zero_radius_preserves_legacy_points():
    for radius, stamp in ((0., 1_000_000_000), (2.155, -2_000_000_000)):
        observed = np.array([[42.], [2.]])
        node = capture_node(radius=radius, scan=observed)
        node.target_vessels['a'].stamp_ns = stamp
        node.control_loop()
        points, _, metadata = node.captured[-1]
        np.testing.assert_array_equal(points, observed)
        np.testing.assert_array_equal(metadata['point_radii'], [0.])


def test_a_gated_echo_outside_the_known_hull_cannot_replace_its_body_group():
    # The 4m association gate also admits an echo 3.5m off the target center,
    # beyond its 2.155m known body. It must not compete for the body's one slot.
    node = capture_node(scan=np.array([[20.1], [3.5]]))
    node.control_loop()
    _, _, metadata = node.captured[-1]
    body = np.asarray(metadata['point_radii']) > 0
    np.testing.assert_array_equal(metadata['point_groups'][body], [0])
    np.testing.assert_array_equal(metadata['point_groups'][~body], [1])


def test_demo_radius_encloses_the_complete_rectangular_target_at_any_heading():
    # The demo target collision is 4 x 1.6 m, centered on its odometry origin.
    corners = np.array([[-2., 2., 2., -2.], [-.8, -.8, .8, .8]])
    for yaw in np.linspace(-math.pi, math.pi, 65):
        rotation = np.array([[math.cos(yaw), -math.sin(yaw)],
                             [math.sin(yaw), math.cos(yaw)]])
        assert np.max(np.linalg.norm(rotation @ corners, axis=0)) <= 2.155


@pytest.mark.parametrize('rules,radius,expected',
                         [(False, 2.155, True), (False, 0., False), (True, 0., True)])
def test_target_subscription_is_available_for_physical_tracking_without_rules(rules, radius, expected):
    # Exercise the actual constructor's subscription wiring without starting a
    # ROS participant or loading the optimizer. Then deliver real-shaped input
    # through its registered callback into the production control-loop seam.
    source = Path(__file__).parents[1]/'neupan_wamv/neupan_node.py'
    tree = ast.parse(source.read_text())
    cls = next(item for item in tree.body if isinstance(item, ast.ClassDef)
               and item.name == 'NeupanWamvNode')
    init = next(item for item in cls.body if isinstance(item, ast.FunctionDef)
                and item.name == '__init__')
    wiring = next(item for item in init.body if isinstance(item, ast.If)
                  and any(isinstance(child, ast.Constant) and child.value == 'target_odom_topics'
                          for child in ast.walk(item)))
    node = capture_node(radius=radius)
    node.enable_colregs = rules
    node.map_frame = 'map'
    node.target_vessels = {}
    node.get_parameter = lambda _: NS(value=['/object/odometry'])
    subscriptions = []
    node.create_subscription = lambda kind, topic, callback, qos: subscriptions.append((topic, callback))
    exec(compile(ast.Module(body=[wiring], type_ignores=[]), str(source), 'exec'),
         {'self': node, 'Odometry': NS})
    assert bool(subscriptions) == expected
    if expected:
        topic, receive = subscriptions[0]
        receive(NS(header=NS(frame_id='map', stamp=NS(sec=1, nanosec=100_000_000)),
            pose=NS(pose=NS(position=NS(x=20., y=0., z=0.),
                            orientation=NS(x=0., y=0., z=0., w=1.))),
            twist=NS(twist=NS(linear=NS(x=1., y=0., z=0.)))))
        assert topic in node.target_vessels
        if radius > 0:
            node.control_loop()
            np.testing.assert_allclose(node.captured[-1][0], [[20.], [0.]])
            np.testing.assert_allclose(node.captured[-1][2]['point_radii'], [2.205])
