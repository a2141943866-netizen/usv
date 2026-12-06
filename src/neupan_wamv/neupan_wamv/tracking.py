"""Project raw target measurements and observed points to one planning epoch."""
import math

import numpy as np

from .colregs import TargetVessel
from .pose_history import quaternion_rotation, stamp_to_ns


def target_from_odometry(message, name, previous, now_ns, timeout, world_frame):
    """Reject bad/old input before it can replace a usable measurement."""
    if message.header.frame_id != world_frame:
        return None
    stamp = stamp_to_ns(message.header.stamp)
    age = (int(now_ns)-stamp)*1e-9
    if stamp < 0 or not 0 <= age < timeout:
        return None
    if previous is not None and stamp <= previous.stamp_ns:
        return None
    p, q = message.pose.pose.position, message.pose.pose.orientation
    vb = message.twist.twist.linear
    values = np.array([p.x, p.y, p.z, q.x, q.y, q.z, q.w, vb.x, vb.y, vb.z], dtype=float)
    if not np.isfinite(values).all():
        return None
    try:
        rotation = quaternion_rotation(values[3:7])
    except ValueError:
        return None
    velocity = rotation @ values[7:10]
    result = TargetVessel(p.x, p.y, velocity[0], velocity[1], name)
    result.stamp_ns = stamp
    return result


def align_targets(targets, epoch_ns, now_ns, timeout, max_extrapolation):
    """Fresh raw tracks projected to the own-odometry planning epoch.

    A measurement newer than own odometry but already received at now may be
    projected backwards by the same bounded constant-velocity approximation.
    The raw track and its timestamp are never changed or repeatedly advanced.
    """
    aligned = {}
    for name in sorted(targets):
        target = targets[name]
        age = (int(now_ns)-target.stamp_ns)*1e-9
        dt = (int(epoch_ns)-target.stamp_ns)*1e-9
        if not 0 <= age < timeout or abs(dt) > max_extrapolation:
            continue
        if not np.isfinite(target.p).all() or not np.isfinite(target.v).all():
            continue
        position = target.p + target.v*dt
        item = TargetVessel(*position[:, 0], *target.v[:, 0], name)
        item.stamp_ns = int(epoch_ns)
        item.measurement_stamp_ns = target.stamp_ns
        aligned[name] = item
    return aligned


def associate_points(points, stamps_ns, static_mask, targets, epoch_ns, now_ns,
                     timeout, max_extrapolation, radius, own_state):
    """Unique nearest-track association at capture time, then motion alignment.

    Returned integer groups share the sorted aligned target-name ordering used
    for virtual points. -1 means unassociated/explicit static observation.
    """
    if points is None:
        return None, None, np.empty(0, dtype=np.int64)
    points = np.asarray(points, dtype=float)
    count = points.shape[1]
    stamps = np.asarray(stamps_ns, dtype=np.int64).reshape(count)
    static = np.asarray(static_mask, dtype=bool).reshape(count)
    velocities = np.zeros_like(points)
    groups = np.full(count, -1, dtype=np.int64)
    aligned = align_targets(targets, epoch_ns, now_ns, timeout, max_extrapolation)
    if not aligned or not count:
        return points, velocities, groups
    points = points.copy()
    names = sorted(aligned)
    measured = [targets[name] for name in names]
    position = np.stack([t.p[:, 0] for t in measured])
    velocity = np.stack([t.v[:, 0] for t in measured])
    capture_dt = (stamps[None, :] - np.array([t.stamp_ns for t in measured])[:, None])*1e-9
    at_capture = position[:, :, None] + velocity[:, :, None]*capture_dt[:, None, :]
    distances = np.linalg.norm(points[None, :, :]-at_capture, axis=1)
    allowed = ((np.abs(capture_dt) <= max_extrapolation)
               & (np.abs((int(epoch_ns)-stamps)*1e-9)[None, :] <= max_extrapolation)
               & ~static[None, :])
    distances[~allowed] = np.inf
    nearest = distances.min(axis=0)
    eligible = (distances <= nearest[None, :]+1e-6) & (distances < radius)
    own = np.asarray(own_state).reshape(-1)
    u, v = (own[3], own[4]) if len(own) >= 5 else (0., 0.)
    c, s = math.cos(own[2]), math.sin(own[2])
    own_velocity = np.array([u*c-v*s, u*s+v*c])

    def priority(index):
        rel = aligned[names[index]].p[:, 0]-own[:2]
        distance = np.linalg.norm(rel)
        closing = -float(rel @ (velocity[index]-own_velocity))/max(distance, 1e-9)
        return (-closing, -float(np.linalg.norm(velocity[index])), names[index],
                float(velocity[index, 0]), float(velocity[index, 1]))

    # Distance tolerance forms a real candidate set; rounding is not an epsilon test.
    for index in sorted(range(len(names)), key=priority):
        selected = eligible[index] & (groups < 0)
        velocities[:, selected] = velocity[index, :, None]
        groups[selected] = index
    points += velocities*((int(epoch_ns)-stamps)*1e-9)[None, :]
    return points, velocities, groups
