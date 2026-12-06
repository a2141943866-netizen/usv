"""Vision cloud integration checks, without a planner process or Gazebo."""
from collections import deque
from types import SimpleNamespace

import numpy as np
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2 as pc2

from neupan_wamv.pose_history import PoseHistory
from neupan_wamv.obstacle_memory import StaticObstacleMemory
from test_control_regressions import isolated_node, node_with_pending_scan, Stamp


def memory_node():
    node = isolated_node()
    node.consume_vision.__func__.__globals__['pc2'] = pc2
    node.consume_vision.__func__.__globals__['PointField'] = PointField
    node.enable_vision_fusion = True
    node.base_frame = 'wamv/base_link'
    node.vision_memory = 5.0
    node.vision_memory_buffer = []
    node.static_vision_memory = StaticObstacleMemory()
    node._vision_static_mask = np.zeros(0, dtype=bool)
    node.pending_vision = deque(maxlen=20)
    node.pose_max_gap_ns = 200_000_000
    node.odom_timeout = 0.5
    node.pose_history = PoseHistory()
    # Capture-time pose differs from the current boat pose during its turn.
    node.pose_history.add(19_000_000_000, [7, 1.5, 0], [0, 0, 0, 1])
    node.state = np.array([[14.8], [2.3], [.5], [0], [0], [0]])
    node.clock_sec = 19.0
    node.get_clock = lambda: SimpleNamespace(now=lambda: Stamp(node.clock_sec))
    node.get_logger = lambda: SimpleNamespace(warn=lambda *a, **kw: None)
    return node


def cloud(points, static_hints=None):
    header = PointCloud2().header
    header.frame_id = 'wamv/base_link'
    header.stamp.sec = 19
    if static_hints is None:
        return pc2.create_cloud_xyz32(header, points)
    fields = [PointField(name=name, offset=4*i, datatype=PointField.FLOAT32, count=1)
              for i, name in enumerate(('x', 'y', 'z', 'static_hint'))]
    return pc2.create_cloud(header, fields, np.column_stack((points, static_hints)).astype(np.float32))


def test_confirmed_buoy_survives_camera_blind_turn_beyond_five_seconds():
    node = memory_node()
    node.vision_callback(cloud([[5, 1, 0]], [1]))
    np.testing.assert_allclose(node.fresh_vision_points_world(), [[12], [2.5]])
    # The recorded failure loses all close-range observations from t=19 to 25.
    node.clock_sec = 25.0
    remembered = node.fresh_vision_points_world()
    assert remembered is not None, 'known nearby static buoy was forgotten during the turn'
    np.testing.assert_allclose(remembered, [[12], [2.5]])


def test_legacy_untagged_cloud_still_expires():
    node = memory_node()
    node.vision_callback(cloud([[5, 1, 0]]))
    assert node.fresh_vision_points_world() is not None
    node.clock_sec = 25.0
    assert node.fresh_vision_points_world() is None


def test_mixed_cloud_retains_only_explicit_static_points():
    node = memory_node()
    node.vision_callback(cloud([[5, 1, 0], [6, 2, 0], [7, 3, 0], [8, 4, 0]],
                               [1, 0, float('nan'), 2]))
    points = node.fresh_vision_points_world()
    assert points.shape == (2, 4)
    assert node._vision_static_mask.tolist() == [False, False, False, True]
    node.clock_sec = 25
    np.testing.assert_allclose(node.fresh_vision_points_world(), [[12], [2.5]])
    assert node._vision_static_mask.tolist() == [True]


def test_empty_frames_do_not_erase_nearby_static_memory():
    node = memory_node()
    node.vision_callback(cloud([[5, 1, 0]], [1]))
    node.fresh_vision_points_world()
    node.vision_callback(cloud(np.empty((0, 3)), []))
    node.fresh_vision_points_world()
    node.clock_sec = 25
    np.testing.assert_allclose(node.fresh_vision_points_world(), [[12], [2.5]])


def test_static_memory_leaves_local_window_and_does_not_return_unobserved():
    node = memory_node()
    node.vision_callback(cloud([[5, 1, 0]], [1]))
    node.fresh_vision_points_world()
    node.clock_sec = 25
    node.state[0, 0] = 40
    assert node.fresh_vision_points_world() is None
    node.state[0, 0] = 14
    assert node.fresh_vision_points_world() is None


def test_static_observations_are_deduplicated_in_world_space():
    node = memory_node()
    for _ in range(100):
        node.vision_callback(cloud([[5.01, 1.01, 0]], [1]))
        node.fresh_vision_points_world()
    # A different camera-time pose sees the same world point.
    node.pose_history.add(20_000_000_000, [8, 1.5, 0], [0, 0, 0, 1])
    node.clock_sec = 20
    msg = cloud([[4.02, 1.02, 0]], [1])
    msg.header.stamp.sec = 20
    node.vision_callback(msg)
    points = node.fresh_vision_points_world()
    assert points.shape == (2, 1)
    np.testing.assert_allclose(points, [[12.02], [2.52]])
    assert not node.vision_memory_buffer


def test_capacity_retains_nearest_points_even_when_far_points_arrive_last():
    memory = StaticObstacleMemory(radius=20, max_points=3, cell_size=.25)
    memory.add(np.array([[1, 2, 3], [0, 0, 0]]), [0, 0])
    memory.add(np.array([[19, 18, 17], [0, 0, 0]]), [0, 0])
    np.testing.assert_allclose(memory.points(), [[1, 2, 3], [0, 0, 0]])


def test_stale_or_future_static_cloud_cannot_seed_memory():
    for now in (18, 25):
        node = memory_node()
        node.clock_sec = now
        node.vision_callback(cloud([[5, 1, 0]], [1]))
        assert node.fresh_vision_points_world() is None


def test_world_reset_clears_both_memories_and_pending_clouds():
    node = memory_node()
    node.vision_callback(cloud([[5, 1, 0], [6, 2, 0]], [1, 0]))
    node.fresh_vision_points_world()
    node.vision_callback(cloud([[5, 1, 0]], [1]))
    node.require_goal = True
    node.colregs = None
    node.planner_ref_speed = 1.8
    node.planner = SimpleNamespace(set_reference_speed=lambda _: None, reset=lambda: None)
    node.pending_scans = deque()
    node.target_vessels = {}
    node.send_thrust = lambda *args, **kwargs: None
    node.on_world_reset()
    assert not node.pending_vision and not node.vision_memory_buffer
    assert node.static_vision_memory.points() is None
    assert node._vision_static_mask.size == 0
    assert node.pose_history.latest_stamp_ns is None


def test_known_static_buoy_does_not_inherit_nearby_vessel_velocity():
    node = node_with_pending_scan(None)
    node.target_timeout = 2
    node.target_assoc_radius = 4
    node.target_vessels = {'moving': SimpleNamespace(
        p=np.array([[12], [2.5]]), v=np.array([[1], [2]]), stamp_ns=1_100_000_000)}
    node.fresh_vision_points_world = lambda: np.array([[12, 12], [2.5, 2.5]])
    node._vision_static_mask = np.array([True, False])
    node._vision_point_stamps_ns = np.array([1_100_000_000, 1_100_000_000])
    node.control_loop()
    np.testing.assert_allclose(node.planner_calls[-1][2], [[0, 1], [0, 2]])
