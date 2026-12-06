"""Timestamped world-from-body poses shared by perception and fusion."""
from bisect import bisect_left
from dataclasses import dataclass

import numpy as np


def stamp_to_ns(stamp):
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def quaternion_rotation(quaternion):
    """Return the rotation matrix for a ROS quaternion in xyzw order."""
    q = np.asarray(quaternion, dtype=float).reshape(4)
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError('pose quaternion must be finite and nonzero')
    x, y, z, w = q / norm
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


@dataclass(frozen=True)
class PoseSample:
    stamp_ns: int
    position: np.ndarray
    quaternion: np.ndarray

    @property
    def rotation(self):
        return quaternion_rotation(self.quaternion)


class PoseHistory:
    """Bounded pose history; never substitute an extrapolated/latest pose."""

    def __init__(self, duration_ns=5_000_000_000):
        self.duration_ns = int(duration_ns)
        self._samples = []

    @property
    def latest_stamp_ns(self):
        return self._samples[-1].stamp_ns if self._samples else None

    def clear(self):
        self._samples.clear()

    def add(self, stamp_ns, position, quaternion):
        """Add a sample; return True if a backwards stamp reset the history."""
        stamp_ns = int(stamp_ns)
        p = np.asarray(position, dtype=float).reshape(3).copy()
        q = np.asarray(quaternion, dtype=float).reshape(4).copy()
        norm = np.linalg.norm(q)
        if not np.all(np.isfinite(p)) or not np.isfinite(norm) or norm < 1e-12:
            raise ValueError('pose must have finite position and a nonzero quaternion')
        q /= norm
        reset = self.latest_stamp_ns is not None and stamp_ns < self.latest_stamp_ns
        if reset:
            self.clear()
        sample = PoseSample(stamp_ns, p, q)
        if self.latest_stamp_ns == stamp_ns:
            self._samples[-1] = sample
        else:
            self._samples.append(sample)
        cutoff = stamp_ns - self.duration_ns
        self._samples = [s for s in self._samples if s.stamp_ns >= cutoff]
        return reset

    def lookup(self, stamp_ns, max_gap_ns=200_000_000):
        """Interpolate between surrounding poses, or return None if unavailable."""
        stamp_ns = int(stamp_ns)
        index = bisect_left([s.stamp_ns for s in self._samples], stamp_ns)
        if index < len(self._samples) and self._samples[index].stamp_ns == stamp_ns:
            return self._samples[index]
        if index == 0 or index == len(self._samples):
            return None
        a, b = self._samples[index-1:index+1]
        gap = b.stamp_ns - a.stamp_ns
        if gap > max_gap_ns:
            return None
        t = (stamp_ns-a.stamp_ns) / gap
        qa, qb = a.quaternion, b.quaternion
        dot = float(np.dot(qa, qb))
        if dot < 0:
            qb, dot = -qb, -dot
        dot = float(np.clip(dot, -1, 1))
        if dot > 0.9995:
            q = (1-t)*qa + t*qb
        else:
            angle = np.arccos(dot)
            q = (np.sin((1-t)*angle)*qa + np.sin(t*angle)*qb) / np.sin(angle)
        q /= np.linalg.norm(q)
        return PoseSample(stamp_ns, (1-t)*a.position + t*b.position, q)
