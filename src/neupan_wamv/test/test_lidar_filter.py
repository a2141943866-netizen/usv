"""Unit tests for 3D LiDAR world-height clearance bandpass filtering."""
import math
import numpy as np

from neupan_wamv.lidar_filter import filter_3d_pointcloud_world
from neupan_wamv.pose_history import PoseSample


def _pose(x=0.0, y=0.0, z=0.0, pitch_deg=0.0, yaw_deg=0.0):
    p = math.radians(pitch_deg)
    y_rad = math.radians(yaw_deg)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y_rad), math.sin(y_rad)
    # ZYX Euler quaternion for roll=0, pitch=p, yaw=y_rad
    qx = -math.sin(p / 2) * math.sin(y_rad / 2)
    qy = math.sin(p / 2) * math.cos(y_rad / 2)
    qz = math.cos(p / 2) * math.sin(y_rad / 2)
    qw = math.cos(p / 2) * math.cos(y_rad / 2)
    return PoseSample(0, np.array([x, y, z], dtype=float), np.array([qx, qy, qz, qw], dtype=float))


def test_overhead_bridge_deck_rejected_even_under_10_5_deg_pitch_up():
    # Negative pitch in ENU (x forward, y left, z up) tilts the bow UP (+z).
    pose = _pose(x=10.0, y=0.0, z=0.0, pitch_deg=-10.5)
    # A beam at sensor angle 0 (z_sensor=0) at range 10 m pitches up to
    # world z ≈ 1.8 + 10.7 * sin(10.5°) ≈ 3.75 m (hitting an overhead girder).
    # A second point sits on a bridge pier at world z ≈ 1.0 m.
    deck_sensor = np.array([[10.0, 0.0, 0.0]])
    pier_world = np.array([25.0, 2.6, 1.0])
    pier_base = pose.rotation.T @ (pier_world - pose.position)
    pier_sensor = (pier_base - np.array([0.7, 0.0, 1.8])).reshape(1, 3)
    water_world = np.array([18.0, 0.0, 0.02])
    water_base = pose.rotation.T @ (water_world - pose.position)
    water_sensor = (water_base - np.array([0.7, 0.0, 1.8])).reshape(1, 3)

    cloud = np.vstack([deck_sensor, pier_sensor, water_sensor])
    pts, stats = filter_3d_pointcloud_world(
        cloud, pose, z_min=0.15, z_max=2.50, grid_cell=0.25, return_stats=True
    )
    assert stats['rejected_high'] == 1
    assert stats['rejected_low'] == 1
    assert stats['kept'] == 1
    np.testing.assert_allclose(pts[:, 0], [25.0, 2.6], atol=1e-6)


def test_disabling_upper_clearance_leaks_overhead_bridge_deck():
    pose = _pose(x=10.0, y=0.0, z=0.0, pitch_deg=-10.5)
    deck_sensor = np.array([[10.0, 0.0, 0.0]])
    pts, stats = filter_3d_pointcloud_world(
        deck_sensor, pose, z_min=0.15, z_max=100.0, grid_cell=0.25, return_stats=True
    )
    assert stats['rejected_high'] == 0
    assert stats['kept'] == 1
    assert pts.shape == (2, 1)


def test_self_hits_and_nonfinite_points_are_removed_and_grid_is_order_invariant():
    pose = _pose(x=0.0, y=0.0, z=0.0)
    self_hit = np.array([[0.0, 0.5, -0.5]])  # base (0.7, 0.5) inside self box
    nan_pt = np.array([[np.nan, 0.0, 0.0]])
    wall_a = np.array([[10.0, 2.55, 0.0]])
    wall_b = np.array([[10.02, 2.58, 0.0]])  # same 0.25 m cell, farther from origin
    cloud = np.vstack([self_hit, nan_pt, wall_a, wall_b])
    pts_fwd = filter_3d_pointcloud_world(cloud, pose, grid_cell=0.25)
    pts_rev = filter_3d_pointcloud_world(cloud[::-1], pose, grid_cell=0.25)
    assert pts_fwd.shape == (2, 1)
    np.testing.assert_allclose(pts_fwd, pts_rev, atol=1e-12)
    np.testing.assert_allclose(pts_fwd[:, 0], [10.7, 2.55], atol=1e-6)
