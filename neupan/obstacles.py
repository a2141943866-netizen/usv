"""Bounded obstacle selection using vessel clearance and target provenance.

The returned indices always refer to the caller's columns, so position,
velocity and group labels can be sliced together. These are finite-horizon
selection heuristics, not a collision-avoidance guarantee.
"""
import numpy as np


def point_groups_array(groups, count):
    """Normalize optional provenance; negative values mean untracked points."""
    if groups is None:
        return np.full(count, -1, dtype=np.int64)
    values = np.asarray(groups)
    if (values.shape != (count,) or not np.isfinite(values).all()
            or not np.equal(values, np.floor(values)).all()):
        raise ValueError('point groups must be a finite integer array of length N')
    return np.maximum(values.astype(np.int64), -1)


def _points_and_velocities(points, velocities):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] != 2 or not np.isfinite(points).all():
        raise ValueError('obstacle points must be a finite (2, N) array')
    velocities = np.zeros_like(points) if velocities is None else np.asarray(velocities, dtype=np.float64)
    if velocities.shape != points.shape or not np.isfinite(velocities).all():
        raise ValueError('point velocities must be a finite (2, N) array')
    return points, velocities


def point_radii_array(radii, count):
    """Optional nonnegative disk supports; omitted radii retain point obstacles."""
    if radii is None:
        return np.zeros(count, dtype=np.float64)
    if hasattr(radii, 'detach'):
        radii = radii.detach().cpu().numpy()
    values = np.asarray(radii, dtype=np.float64)
    if values.shape != (count,) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError('point radii must be a finite nonnegative array of length N')
    return values.copy()


def signed_hull_distances(points, vertices):
    """Exact signed point-to-convex-polygon distances in the hull frame."""
    points = np.asarray(points, dtype=np.float64)
    vertices = np.asarray(vertices, dtype=np.float64)
    if (vertices.ndim != 2 or vertices.shape[0] != 2 or vertices.shape[1] < 3
            or not np.isfinite(vertices).all()):
        raise ValueError('vertices must be a finite (2, V) convex polygon')
    edges = np.roll(vertices, -1, axis=1)-vertices
    length2 = np.sum(edges*edges, axis=0)
    if np.any(length2 <= 0):
        raise ValueError('hull vertices must not contain zero-length edges')
    delta = points[:, None, :]-vertices[:, :, None]
    fraction = np.clip(np.sum(delta*edges[:, :, None], axis=0)/length2[:, None], 0., 1.)
    distance2 = np.sum((delta-edges[:, :, None]*fraction[None])**2, axis=0).min(axis=0)
    cross = edges[0, :, None]*delta[1]-edges[1, :, None]*delta[0]
    inside = np.all(cross >= 0, axis=0) | np.all(cross <= 0, axis=0)
    return np.where(inside, -np.sqrt(distance2), np.sqrt(distance2))


def select_by_clearance(points, velocities, clearance, max_points, groups=None,
                        coverage_fraction=.25, point_radii=None):
    """Select risk representatives, target representatives, then spatial coverage.

    The most hazardous point is retained first. Each provenance group gets its
    best representative while capacity permits, ordered by risk if there are
    more groups than slots. Remaining risk slots precede deterministic farthest
    point coverage. Exact duplicates cannot consume multiple slots.
    """
    points, velocities = _points_and_velocities(points, velocities)
    count = points.shape[1]
    groups = point_groups_array(groups, count)
    radii = point_radii_array(point_radii, count)
    clearance = np.asarray(clearance, dtype=np.float64)
    if clearance.shape != (count,) or not np.isfinite(clearance).all():
        raise ValueError('clearance must be a finite array of length N')
    if int(max_points) != max_points or max_points < 0 or not 0 <= coverage_fraction <= 1:
        raise ValueError('selection budget and coverage fraction are invalid')
    budget = int(max_points)
    if count == 0 or budget == 0:
        return np.zeros(0, dtype=np.int64)

    # Canonical tie-breaking is independent of input order and packet layout.
    # Coincident p/v/group disks are nested. Keep the largest support before
    # deduplication so a smaller legacy point cannot erase its coverage.
    canonical = np.lexsort((-radii, groups, velocities[1], velocities[0], points[1], points[0]))
    features = np.vstack((points, velocities, groups))[:, canonical]
    unique = canonical[np.r_[True, np.any(features[:, 1:] != features[:, :-1], axis=0)]]
    risk_order = unique[np.argsort(clearance[unique], kind='stable')]
    if len(unique) <= budget:
        return risk_order

    selected = [int(risk_order[0])]
    chosen = {selected[0]}
    representatives = {}
    for index in risk_order:
        representatives.setdefault(int(groups[index]), int(index))
    representative_set = set(representatives.values())
    for index in risk_order:
        if index in representative_set and index not in chosen and len(selected) < budget:
            selected.append(int(index)); chosen.add(int(index))

    risk_slots = max(len(selected), int(np.ceil(budget*(1.-coverage_fraction))))
    for index in risk_order:
        if len(selected) >= risk_slots:
            break
        if index not in chosen:
            selected.append(int(index)); chosen.add(int(index))

    # Choose geometric coverage rather than uniformly spaced input columns.
    remaining = np.array([i for i in unique if i not in chosen], dtype=np.int64)
    if len(selected) < budget and len(remaining):
        distance2 = np.full(len(remaining), np.inf)
        for index in selected:
            distance2 = np.minimum(distance2, np.sum((points[:, remaining]-points[:, index:index+1])**2, axis=0))
        for _ in range(min(budget-len(selected), len(remaining))):
            slot = int(np.argmax(distance2))
            index = int(remaining[slot])
            selected.append(index)
            distance2 = np.minimum(distance2, np.sum((points[:, remaining]-points[:, index:index+1])**2, axis=0))
            distance2[slot] = -np.inf
    return np.asarray(selected, dtype=np.int64)


def select_obstacle_indices(points, velocities, trajectory, vertices, step_time,
                            max_points, groups=None, coverage_fraction=.25, point_radii=None):
    """Rank moving points by minimum hull clearance along a nominal trajectory."""
    points, velocities = _points_and_velocities(points, velocities)
    radii = point_radii_array(point_radii, points.shape[1])
    trajectory = np.asarray(trajectory, dtype=np.float64)
    if (trajectory.ndim != 2 or trajectory.shape[0] < 3 or trajectory.shape[1] < 1
            or not np.isfinite(trajectory).all() or not np.isfinite(step_time) or step_time <= 0):
        raise ValueError('trajectory and step_time must be finite and valid')
    if points.shape[1] == 0:
        point_groups_array(groups, 0)
        return np.zeros(0, dtype=np.int64)
    risk = np.full(points.shape[1], np.inf)
    for index, state in enumerate(trajectory.T):
        c, s = np.cos(state[2]), np.sin(state[2])
        rotation = np.array([[c, s], [-s, c]])
        local = rotation @ (points+velocities*(index*step_time)-state[:2, None])
        risk = np.minimum(risk, signed_hull_distances(local, vertices))
    return select_by_clearance(points, velocities, risk-radii, max_points, groups,
                               coverage_fraction, point_radii=radii)
