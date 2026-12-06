"""Regression checks for perception geometry and COLREGs velocity use."""
import math
from collections import deque
from types import SimpleNamespace

import numpy as np

from neupan_wamv.colregs import ColregsLayer, TargetVessel
from neupan_wamv.pose_history import PoseHistory
from neupan_wamv.vision_detector_node import VisionDetectorNode


def make_vision():
    node = VisionDetectorNode.__new__(VisionDetectorNode)
    node.fx = node.fy = 640 / math.tan(1.3962634 / 2)
    node.cx, node.cy = 640.0, 360.0
    node.cam_pos = np.array([[0.75], [0.1], [1.5]])
    c, s = math.cos(0.261799), math.sin(0.261799)
    node.R_base_optical = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ np.array(
        [[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    node.water_z = node.water_level = 0.0
    node.min_range, node.max_range = 4.0, 60.0
    c, s = math.cos(math.radians(1)), math.sin(math.radians(1))
    node.image_pose = SimpleNamespace(
        rotation=np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        position=np.array([0.0, 0.0, -0.075]))
    return node


def test_ipm_intersects_world_water_at_image_pose():
    node = make_vision()
    expected = node.image_pose.rotation.T @ (
        np.array([30.0, 0.0, 0.0]) - node.image_pose.position)
    optical = node.R_base_optical.T @ (expected.reshape(3, 1) - node.cam_pos)
    u = node.fx * optical[0, 0] / optical[2, 0] + node.cx
    v = node.fy * optical[1, 0] / optical[2, 0] + node.cy
    np.testing.assert_allclose(node.pixel_to_base(u, v), expected, atol=1e-9)


def test_colregs_detects_collision_with_sway():
    layer = ColregsLayer(d_safe=14, t_horizon=20, keep_radius=4.5, act_range=40)
    own_state = np.array([[0], [0], [0], [2], [0.8], [0]])
    target = TargetVessel(18, 14.4, 1, 0, 'moving_target')
    _, _, infos = layer.virtual_points(own_state, [target])
    assert infos == [('moving_target', 'overtaking', 'give_way')]


def test_colregs_world_reset_drops_latched_encounters():
    layer = ColregsLayer()
    layer._engaged['old'] = ('head_on', True)
    layer.reset()
    assert layer._engaged == {}


def make_timed_vision():
    node = make_vision()
    node.depth_frames = deque(maxlen=16)
    node.pending_images = deque(maxlen=3)
    node.depth_sync_ns = 35_000_000
    node.sync_wait_ns = 50_000_000
    node.image_max_age_ns = 500_000_000
    node.pose_history = PoseHistory()
    node._stream_stamps = {}
    node.last_stamp_sec = -1.0
    node.min_period = 0.1
    node.ranging = 'depth_ipm'
    node._logger = SimpleNamespace(warn=lambda *args, **kwargs: None)
    node.clock_ns = 1_050_000_000
    node._clock = SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=node.clock_ns))
    node.processed = []
    node.process_image = lambda msg: node.processed.append((msg, node.image_pose, node.depth_img))
    return node


def stamped(stamp_ns, **kwargs):
    return SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(
            sec=stamp_ns//1_000_000_000, nanosec=stamp_ns % 1_000_000_000)), **kwargs)


def test_rgb_waits_for_pose_and_matching_depth():
    node = make_timed_vision()
    node.pose_history.add(1_000_000_000, [0, 0, 0], [0, 0, 0, 1])
    rgb = stamped(1_050_000_000)
    node.image_callback(rgb)
    assert not node.processed
    depth = np.full((3, 3), 10, dtype=np.float32)
    node.depth_callback(stamped(1_050_000_000, encoding='32FC1',
                               height=3, width=3, data=depth.tobytes()))
    assert not node.processed
    node.clock_ns = 1_100_000_000
    node.odom_callback(stamped(1_100_000_000, pose=SimpleNamespace(pose=SimpleNamespace(
        position=SimpleNamespace(x=0.1, y=0, z=0),
        orientation=SimpleNamespace(x=0, y=0, z=0, w=1)))))
    assert len(node.processed) == 1
    _, pose, actual_depth = node.processed[0]
    np.testing.assert_allclose(pose.position, [0.05, 0, 0])
    np.testing.assert_array_equal(actual_depth, depth)


def test_old_depth_cannot_override_ipm_fallback():
    node = make_timed_vision()
    depth = np.ones((3, 3))
    node.depth_frames.append((1_000_000_000, depth))
    assert node.depth_for_stamp(1_030_000_000) is depth
    assert node.depth_for_stamp(1_100_000_000) is None
    node.clock_ns = 2_100_000_000
    node.pose_history.add(2_000_000_000, [0, 0, 0], [0, 0, 0, 1])
    node.image_callback(stamped(2_000_000_000))
    assert len(node.processed) == 1
    assert node.processed[0][2] is None


def test_reset_clears_rgb_depth_and_pose_caches_once():
    node = make_timed_vision()
    node.observe_stamp('odom', 2_000_000_000)
    node.observe_stamp('rgb', 2_000_000_000)
    node.observe_stamp('depth', 2_000_000_000)
    node.pose_history.add(2_000_000_000, [0, 0, 0], [0, 0, 0, 1])
    node.depth_frames.append((2_000_000_000, np.ones((3, 3))))
    node.pending_images.append(stamped(2_000_000_000))
    node.observe_stamp('odom', 0)
    assert not node.depth_frames and not node.pending_images
    assert node.pose_history.latest_stamp_ns is None
    assert node.depth_img is None and node.image_pose is None
    node.pose_history.add(0, [0, 0, 0], [0, 0, 0, 1])
    node.observe_stamp('rgb', 0)
    assert node.pose_history.lookup(0) is not None


def test_pending_rgb_expires_without_pose():
    node = make_timed_vision()
    node.clock_ns = 2_000_000_000
    node.image_callback(stamped(1_000_000_000))
    assert not node.pending_images and not node.processed


def test_depth_keeps_height_for_full_world_rotation():
    node = make_vision()
    expected = node.cam_pos[:, 0] + node.R_base_optical @ [0, 0, 10]
    np.testing.assert_allclose(node.depth_pixel_to_base(node.cx, node.cy, 10), expected)


def test_ipm_without_image_time_pose_emits_no_invented_geometry():
    node = make_vision()
    node.image_pose = None
    assert node.pixel_to_base(640, 500) is None


def test_invalid_odom_or_depth_does_not_wipe_perception_caches():
    node = make_timed_vision()
    node.observe_stamp('odom', 2_000_000_000)
    node.observe_stamp('depth', 2_000_000_000)
    node.pose_history.add(2_000_000_000, [0, 0, 0], [0, 0, 0, 1])
    node.depth_frames.append((2_000_000_000, np.ones((3, 3))))
    bad_odom = stamped(0, pose=SimpleNamespace(pose=SimpleNamespace(
        position=SimpleNamespace(x=0.0, y=0.0, z=0.0),
        orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=0.0))))
    node.odom_callback(bad_odom)
    bad_depth = stamped(0, encoding='UNKNOWN', height=3, width=3, data=b'')
    node.depth_callback(bad_depth)
    assert node.pose_history.latest_stamp_ns == 2_000_000_000
    assert len(node.depth_frames) == 1
