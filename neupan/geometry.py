"""Planar convex-hull clearance for recorded or simulated acceptance traces.

Vertices are ordered local coordinates with shape (2, N). Poses contain at
least [x, y, yaw]. Point and polygon obstacles have different semantics;
passing only another vessel's vertices to the point API misses edge crossings.
"""
import math

import numpy as np


def _pose(state):
    value = np.asarray(state, dtype=float).reshape(-1)
    if value.size < 3 or not np.isfinite(value[:3]).all():
        raise ValueError('A finite x/y/yaw pose is required')
    return value[:3].copy()


def _polygon(vertices):
    value = np.asarray(vertices, dtype=float)
    if value.ndim != 2 or value.shape[0] != 2 or not np.isfinite(value).all():
        raise ValueError('Polygon vertices must be a finite (2, N) array')
    indices = []
    for index in range(value.shape[1]):
        if not indices or np.linalg.norm(value[:, index]-value[:, indices[-1]]) > 1e-12:
            indices.append(index)
    if len(indices) > 1 and np.linalg.norm(value[:, indices[0]]-value[:, indices[-1]]) <= 1e-12:
        indices.pop()
    value = value[:, indices].copy()
    if value.shape[1] < 3:
        raise ValueError('A polygon needs at least three distinct vertices')
    edges = np.roll(value, -1, axis=1)-value
    offsets = value[:, None, :]-value[:, :, None]
    cross = edges[0, :, None]*offsets[1]-edges[1, :, None]*offsets[0]
    scale = max(1., float(np.linalg.norm(edges, axis=0).max()))
    tolerance = 1e-12*scale**2
    twice_area = np.sum(value[0]*np.roll(value[1], -1)-value[1]*np.roll(value[0], -1))
    if abs(twice_area) <= tolerance or not (
            np.all(cross >= -tolerance) or np.all(cross <= tolerance)):
        raise ValueError('Vertices must describe an ordered nondegenerate convex polygon')
    return value


def _transform(pose, vertices):
    cosine, sine = math.cos(pose[2]), math.sin(pose[2])
    return np.array([[cosine, -sine], [sine, cosine]]) @ vertices + pose[:2, None]


def transform_polygon(state, vertices):
    """Transform a local ordered convex polygon into world coordinates."""
    return _transform(_pose(state), _polygon(vertices))


def _point_edge_distances(points, vertices):
    edges = np.roll(vertices, -1, axis=1)-vertices
    offsets = points[:, None, :]-vertices[:, :, None]
    length_squared = np.sum(edges**2, axis=0)
    fraction = np.clip(np.sum(offsets*edges[:, :, None], axis=0)
                       / length_squared[:, None], 0., 1.)
    delta = offsets-edges[:, :, None]*fraction[None, :, :]
    return np.sqrt(np.sum(delta**2, axis=0)), offsets, edges


def _point_clearance(pose, points, vertices):
    if points is None or points.shape[1] == 0:
        return math.inf
    cosine, sine = math.cos(pose[2]), math.sin(pose[2])
    local = np.array([[cosine, sine], [-sine, cosine]]) @ (points-pose[:2, None])
    distances, offsets, edges = _point_edge_distances(local, vertices)
    distances = distances.min(axis=0)
    cross = edges[0, :, None]*offsets[1]-edges[1, :, None]*offsets[0]
    inside = np.all(cross >= 0., axis=0) | np.all(cross <= 0., axis=0)
    return float(np.where(inside, -distances, distances).min())


def _points(points):
    if points is None:
        return None
    value = np.asarray(points, dtype=float)
    if value.ndim != 2 or value.shape[0] != 2 or not np.isfinite(value).all():
        raise ValueError('Obstacle points must be a finite (2, N) array')
    return value


def hull_clearance(state, points, vertices):
    """Signed Euclidean distance from world obstacle points to a convex hull.

    Negative means a point is inside, zero is contact, and an empty observation
    returns infinity. Use polygon_clearance for a filled polygon obstacle.
    """
    return _point_clearance(_pose(state), _points(points), _polygon(vertices))


def _polygon_clearance(first, second):
    edges = np.hstack((np.roll(first, -1, axis=1)-first,
                       np.roll(second, -1, axis=1)-second))
    axes = np.vstack((-edges[1], edges[0]))/np.linalg.norm(edges, axis=0)
    first_projection, second_projection = axes.T @ first, axes.T @ second
    amin, amax = first_projection.min(axis=1), first_projection.max(axis=1)
    bmin, bmax = second_projection.min(axis=1), second_projection.max(axis=1)
    gaps = np.maximum(bmin-amax, amin-bmax)
    magnitude = max(1., float(np.abs(first_projection).max()), float(np.abs(second_projection).max()))
    tolerance = 32*np.finfo(float).eps*magnitude
    if np.any(gaps > tolerance):
        # For disjoint segments their minimum is attained at an endpoint of
        # at least one segment. SAT alone is not the corner-to-corner distance.
        first_to_second = _point_edge_distances(first, second)[0].min()
        second_to_first = _point_edge_distances(second, first)[0].min()
        return float(min(first_to_second, second_to_first))
    # Minimum translation to separate convex hulls. This expression also
    # handles containment; the width of the interval intersection does not.
    penetration = np.minimum(amax-bmin, bmax-amin).min()
    return -float(max(0., penetration))


def polygon_clearance(state_a, vertices_a, state_b, vertices_b):
    """Signed separation of two filled convex polygons.

    Positive is the exact Euclidean edge distance, zero is touching, and
    negative is the minimum translation depth needed to separate overlap.
    Containment and crossing edges are checked even when all corners lie
    outside the other polygon.
    """
    first = _transform(_pose(state_a), _polygon(vertices_a))
    second = _transform(_pose(state_b), _polygon(vertices_b))
    return _polygon_clearance(first, second)


def _interpolation(start, end, vertices):
    start, end = _pose(start), _pose(end)
    change = end-start
    change[2] = (change[2]+math.pi) % (2*math.pi)-math.pi
    radius = float(np.linalg.norm(vertices, axis=0).max())
    travel = float(np.linalg.norm(change[:2]))+radius*abs(change[2])
    return start, change, travel


def _steps(travel, resolution):
    if not math.isfinite(resolution) or resolution <= 0.:
        raise ValueError('resolution must be finite and positive')
    return max(1, int(math.ceil(travel/resolution)))


def swept_hull_clearance(start, end, points, vertices, resolution=.02):
    """Lower bound for static points along linear XY/shortest-yaw interpolation.

    Subtract half the maximum vertex travel per sample interval. The bound
    covers only this interpolation, not unobserved physical motion or tilt.
    """
    vertices, points = _polygon(vertices), _points(points)
    start, change, travel = _interpolation(start, end, vertices)
    steps = _steps(travel, resolution)
    minimum = min(_point_clearance(start+(index/steps)*change, points, vertices)
                  for index in range(steps+1))
    return minimum-travel/(2*steps)


def swept_polygon_clearance(start_a, end_a, vertices_a, start_b, end_b, vertices_b,
                            resolution=.02):
    """Lower bound for two simultaneously interpolated moving convex hulls.

    Each hull uses linear XY and shortest-yaw interpolation. Their translation
    plus radius*yaw travel bounds add, bounding relative Hausdorff displacement.
    Subtracting half a sample interval's bound prevents a between-sample
    collision from receiving a positive certificate. A nonpositive result may
    mean overlap or insufficient resolution; it is not a measured penetration
    depth. This does not certify unknown motion, heave, roll, or pitch.
    """
    vertices_a, vertices_b = _polygon(vertices_a), _polygon(vertices_b)
    start_a, change_a, travel_a = _interpolation(start_a, end_a, vertices_a)
    start_b, change_b, travel_b = _interpolation(start_b, end_b, vertices_b)
    travel = travel_a+travel_b
    steps = _steps(travel, resolution)
    minimum = min(_polygon_clearance(
        _transform(start_a+(index/steps)*change_a, vertices_a),
        _transform(start_b+(index/steps)*change_b, vertices_b))
        for index in range(steps+1))
    return minimum-travel/(2*steps)
