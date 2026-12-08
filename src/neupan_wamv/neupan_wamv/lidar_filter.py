"""3D LiDAR world-height clearance bandpass filter for bridge water areas.

Transforms 3D sensor-frame point clouds into the world ENU frame using the
full 6-DOF pose (roll, pitch, yaw, heave) at the scan timestamp, rejects
water-surface clutter below z_min and overhead bridge-deck structures above
z_max, removes own-hull self-returns, and applies deterministic 2D grid
deduplication to preserve compact obstacle boundaries.
"""

import numpy as np


DEFAULT_SELF_BOX = (-2.95, 2.70, -1.35, 1.35)


def filter_3d_pointcloud_world(
    points_sensor,
    pose,
    lidar_offset=(0.7, 0.0, 1.8),
    z_min=0.15,
    z_max=2.50,
    range_min=0.5,
    range_max=60.0,
    self_box=DEFAULT_SELF_BOX,
    grid_cell=0.25,
    return_stats=False,
):
    """Filter a (N, 3) sensor-frame point cloud into (2, M) world XY points.

    Args:
        points_sensor: (N, 3) array in the LiDAR frame (aligned with base_link
            axes, translated by lidar_offset).
        pose: PoseSample with .position (3,) and .rotation (3, 3) (world from base).
        lidar_offset: (x, y, z) sensor mounting offset in base_link.
        z_min: lower world-Z bound (m) rejecting water splash / surface clutter.
        z_max: upper world-Z bound (m) rejecting overhead bridge girders / decks.
        range_min: minimum horizontal range (m) in base_link.
        range_max: maximum horizontal range (m) in base_link.
        self_box: (x_min, x_max, y_min, y_max) AABB in base_link to reject
            returns from the USV's own pontoons/superstructure, or None.
        grid_cell: 2D XY voxel cell size (m) for deterministic deduplication
            (<= 0 disables deduplication).
        return_stats: if True, return (points_2d, stats_dict).

    Returns:
        points_2d: (2, M) float64 array in world XY, or None if no points remain.
    """
    pts = np.asarray(points_sensor, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 3:
        stats = dict(raw=0, finite=0, rejected_low=0, rejected_high=0, kept=0)
        return (None, stats) if return_stats else None

    pts = pts[:, :3]
    raw_count = int(pts.shape[0])
    finite_mask = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite_mask]
    finite_count = int(pts.shape[0])
    if finite_count == 0:
        stats = dict(raw=raw_count, finite=0, rejected_low=0, rejected_high=0, kept=0)
        return (None, stats) if return_stats else None

    offset = np.asarray(lidar_offset, dtype=np.float64).reshape(1, 3)
    base = pts + offset

    horiz_r2 = base[:, 0] ** 2 + base[:, 1] ** 2
    keep = (horiz_r2 >= range_min ** 2) & (horiz_r2 <= range_max ** 2)
    if self_box is not None:
        x_lo, x_hi, y_lo, y_hi = self_box
        in_self = (
            (base[:, 0] >= x_lo) & (base[:, 0] <= x_hi)
            & (base[:, 1] >= y_lo) & (base[:, 1] <= y_hi)
        )
        keep &= ~in_self
    base = base[keep]
    if base.shape[0] == 0:
        stats = dict(raw=raw_count, finite=finite_count, rejected_low=0, rejected_high=0, kept=0)
        return (None, stats) if return_stats else None

    # Full 6-DOF transform (roll, pitch, yaw, heave) to world ENU frame
    world = (pose.rotation @ base.T) + pose.position.reshape(3, 1)
    zw = world[2]

    low_mask = zw < z_min
    high_mask = zw > z_max
    band_mask = (~low_mask) & (~high_mask)
    rejected_low = int(np.sum(low_mask))
    rejected_high = int(np.sum(high_mask))

    xy = world[:2, band_mask]
    if xy.shape[1] == 0:
        stats = dict(
            raw=raw_count,
            finite=finite_count,
            rejected_low=rejected_low,
            rejected_high=rejected_high,
            kept=0,
        )
        return (None, stats) if return_stats else None

    if grid_cell is not None and grid_cell > 0.0:
        # Deterministic 2D voxel deduplication: keep the point closest to the
        # own vessel in each cell, with canonical tie-breaking.
        origin = pose.position[:2].reshape(2, 1)
        dist2 = np.sum((xy - origin) ** 2, axis=0)
        cells = np.floor(xy / float(grid_cell)).astype(np.int64)
        order = np.lexsort((xy[1], xy[0], dist2, cells[1], cells[0]))
        cells_sorted = cells[:, order]
        first = np.r_[True, np.any(cells_sorted[:, 1:] != cells_sorted[:, :-1], axis=0)]
        xy = xy[:, order[first]]

    stats = dict(
        raw=raw_count,
        finite=finite_count,
        rejected_low=rejected_low,
        rejected_high=rejected_high,
        kept=int(xy.shape[1]),
    )
    return (xy, stats) if return_stats else xy
