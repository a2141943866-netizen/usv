"""Bounded local map for explicitly classified static vision obstacles."""
import math

import numpy as np


class StaticObstacleMemory:
    """Keep one observed world point per cell while it is near the boat.

    Time alone cannot make a known fixed buoy disappear during a blind turn.
    Distance and capacity bound this local map; capacity eviction retains the
    nearest points. Only callers with an explicit static classification may add
    points here. Dynamic and unclassified observations need a separate TTL.
    """

    def __init__(self, radius=20.0, max_points=2048, cell_size=0.25):
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError('static memory radius must be positive and finite')
        if not math.isfinite(cell_size) or cell_size <= 0:
            raise ValueError('static memory cell size must be positive and finite')
        if max_points < 1 or int(max_points) != max_points:
            raise ValueError('static memory capacity must be a positive integer')
        self.radius = float(radius)
        self.max_points = int(max_points)
        self.cell_size = float(cell_size)
        self._cells = {}

    def clear(self):
        self._cells.clear()

    def add(self, points, center):
        """Add (2, N) world points, using the current boat position for bounds."""
        center = np.asarray(center, dtype=float).reshape(2)
        for point in np.asarray(points, dtype=float).reshape(2, -1).T:
            if not np.all(np.isfinite(point)):
                continue
            if np.linalg.norm(point - center) > self.radius:
                continue
            key = tuple(np.floor(point / self.cell_size).astype(np.int64))
            self._cells[key] = point.copy()
        self.prune(center)

    def prune(self, center):
        center = np.asarray(center, dtype=float).reshape(2)
        nearby = [(key, point, float(np.sum((point-center)**2)))
                  for key, point in self._cells.items()]
        nearby = [entry for entry in nearby if entry[2] <= self.radius**2]
        if len(nearby) > self.max_points:
            nearby.sort(key=lambda entry: entry[2])
            nearby = nearby[:self.max_points]
        self._cells = {key: point for key, point, _ in nearby}

    def points(self):
        """Return a copy of the (2, N) world cloud, or None when empty."""
        return np.column_stack(list(self._cells.values())) if self._cells else None
