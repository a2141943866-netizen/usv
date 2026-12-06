"""Independent geometric checks for point and two-vessel acceptance metrics."""
from pathlib import Path
import importlib.util

import numpy as np
import pytest
import yaml

from neupan.geometry import (
    hull_clearance, polygon_clearance, swept_hull_clearance,
    swept_polygon_clearance, transform_polygon,
)

ROOT = Path(__file__).resolve().parents[1]
SQUARE = np.array([[-1., 1., 1., -1.], [-1., -1., 1., 1.]])


def pose(x=0., y=0., yaw=0.):
    return np.array([x, y, yaw]).reshape(3, 1)


def test_crossed_vessel_edges_are_detected_when_all_target_vertices_are_outside():
    config = yaml.safe_load((ROOT/'src/neupan_wamv/config/planner_usv3dof.yaml').read_text())
    own = np.asarray(config['robot']['vertices']).T
    target = np.array([[-.4, .4, .4, -.4], [-3., -3., 3., 3.]])
    # The old point metric is valid for points but cannot certify a polygon:
    # these four corners lie outside the WAM-V while both filled hulls cross.
    assert hull_clearance(pose(), target, own) > 1.
    assert polygon_clearance(pose(), own, pose(), target) < 0.


@pytest.mark.parametrize('other_pose,expected', [
    (pose(3., 0.), 1.), (pose(3., 4.), np.sqrt(5.)),
    (pose(2., 0.), 0.), (pose(2., 2.), 0.),
    (pose(.5, 0.), -1.5), (pose(), -2.),
])
def test_polygon_separation_touch_and_overlap(other_pose, expected):
    assert polygon_clearance(pose(), SQUARE, other_pose, SQUARE) == pytest.approx(expected)


def test_containment_returns_penetration_translation_and_is_symmetric():
    outer, inner = 3*SQUARE, SQUARE
    assert polygon_clearance(pose(), outer, pose(), inner) == pytest.approx(-4.)
    assert polygon_clearance(pose(), inner, pose(), outer) == pytest.approx(-4.)


def test_winding_closed_polygons_and_rigid_transform_do_not_change_clearance():
    first, second = pose(1., 2., .6), pose(4., 3., -.2)
    expected = polygon_clearance(first, SQUARE, second, .7*SQUARE)
    closed = np.column_stack((SQUARE[:, ::-1], SQUARE[:, -1]))
    assert polygon_clearance(first, closed, second, .7*SQUARE) == pytest.approx(expected)
    assert polygon_clearance(second, .7*SQUARE, first, SQUARE) == pytest.approx(expected)
    offset = np.array([[10.], [-8.]])
    a, b = first.copy(), second.copy()
    a[:2] += offset
    b[:2] += offset
    assert polygon_clearance(a, SQUARE, b, .7*SQUARE) == pytest.approx(expected)


def test_swept_polygon_bound_catches_between_sample_crossing_of_both_vessels():
    tiny = .1*SQUARE
    a0, a1, b0, b1 = pose(-2.), pose(2.), pose(2.), pose(-2.)
    assert polygon_clearance(a0, tiny, b0, tiny) > 0.
    assert polygon_clearance(a1, tiny, b1, tiny) > 0.
    # Deliberately one coarse interval: subtracting the sum of both vessels'
    # travel bounds must prevent a false positive clearance certificate.
    assert swept_polygon_clearance(a0, a1, tiny, b0, b1, tiny, resolution=100.) <= 0.


def test_swept_polygon_bound_is_below_dense_sampled_rotating_trajectory():
    a0, a1 = pose(-1.4, .8, -.4), pose(1.1, .2, .5)
    b0, b1 = pose(2.9, 1.8, 1.4), pose(2.6, 2.4, .8)
    a, b = .4*SQUARE, np.array([[-.2, .2, .2, -.2], [-1., -1., 1., 1.]])
    bound = swept_polygon_clearance(a0, a1, a, b0, b1, b, resolution=.2)
    dense = min(polygon_clearance(a0+t*(a1-a0), a, b0+t*(b1-b0), b)
                for t in np.linspace(0., 1., 2001))
    assert bound <= dense + 1e-10
    assert dense-bound <= .1+1e-6


def test_both_sweeps_interpolate_wrapped_yaw_by_the_shortest_arc():
    start, wrapped, unwrapped = pose(yaw=np.pi-.02), pose(yaw=-np.pi+.02), pose(yaw=np.pi+.02)
    other = pose(5.)
    expected = swept_polygon_clearance(start, unwrapped, SQUARE, other, other, SQUARE)
    assert swept_polygon_clearance(start, wrapped, SQUARE, other, other, SQUARE) == pytest.approx(expected)
    points = np.array([[5.], [0.]])
    assert swept_hull_clearance(start, wrapped, points, SQUARE) == pytest.approx(
        swept_hull_clearance(start, unwrapped, points, SQUARE))


def test_point_api_retains_signed_distance_and_empty_observation_behavior():
    assert hull_clearance(pose(), np.array([[3.], [0.]]), SQUARE) == pytest.approx(2.)
    assert hull_clearance(pose(), np.array([[0.], [0.]]), SQUARE) == pytest.approx(-1.)
    assert hull_clearance(pose(), None, SQUARE) == np.inf
    assert hull_clearance(pose(), np.empty((2, 0)), SQUARE) == np.inf
    assert swept_hull_clearance(pose(), pose(1.), None, SQUARE) == np.inf


@pytest.mark.parametrize('invalid', [
    np.zeros((2, 3)), np.array([[0., 1., 0.], [0., 0., np.nan]]),
    np.array([[0., 2., 1., 2., 0.], [0., 0., .3, 2., 2.]]),
])
def test_invalid_or_nonconvex_geometry_cannot_produce_a_positive_certificate(invalid):
    with pytest.raises(ValueError):
        polygon_clearance(pose(), invalid, pose(5.), SQUARE)


def test_nonfinite_poses_and_nonpositive_resolution_are_rejected():
    with pytest.raises(ValueError):
        polygon_clearance(pose(np.nan), SQUARE, pose(5.), SQUARE)
    with pytest.raises(ValueError):
        swept_polygon_clearance(pose(), pose(), SQUARE, pose(5.), pose(5.), SQUARE, resolution=0.)


def test_offline_example_keeps_the_point_api_available():
    spec = importlib.util.spec_from_file_location('offline_geometry', ROOT/'example/wamv/test_usv3dof.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.hull_clearance is hull_clearance
    assert module.swept_hull_clearance is swept_hull_clearance
