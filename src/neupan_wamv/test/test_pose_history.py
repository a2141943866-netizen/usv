"""Pose interpolation must preserve acquisition time and simulation epochs."""
import math

import numpy as np

from neupan_wamv.pose_history import PoseHistory, stamp_to_ns


def test_pose_history_interpolates_translation_and_shortest_quaternion_arc():
    history = PoseHistory()
    qa = [0, 0, math.sin(math.radians(170)/2), math.cos(math.radians(170)/2)]
    qb = [0, 0, math.sin(math.radians(-170)/2), math.cos(math.radians(-170)/2)]
    history.add(1_000_000_000, [0, 1, 2], qa)
    history.add(1_100_000_000, [2, 3, 4], qb)
    pose = history.lookup(1_050_000_000)
    np.testing.assert_allclose(pose.position, [1, 2, 3])
    np.testing.assert_allclose(pose.rotation @ [1, 0, 0], [-1, 0, 0], atol=1e-12)


def test_pose_history_does_not_extrapolate_or_bridge_large_gaps():
    history = PoseHistory()
    history.add(1_000_000_000, [0, 0, 0], [0, 0, 0, 1])
    history.add(2_000_000_000, [1, 0, 0], [0, 0, 0, 1])
    assert history.lookup(999_999_999) is None
    assert history.lookup(2_000_000_001) is None
    assert history.lookup(1_500_000_000) is None
    np.testing.assert_array_equal(history.lookup(2_000_000_000).position, [1, 0, 0])


def test_pose_history_reset_drops_previous_epoch():
    history = PoseHistory()
    history.add(2_000_000_000, [10, 0, 0], [0, 0, 0, 1])
    assert history.add(0, [0, 0, 0], [0, 0, 0, 1])
    assert history.lookup(2_000_000_000) is None
    assert history.lookup(0) is not None


def test_nanoseconds_are_not_rounded_through_float_seconds():
    class Stamp:
        sec = 1_700_000_000
        nanosec = 123_456_789
    assert stamp_to_ns(Stamp()) == 1_700_000_000_123_456_789
