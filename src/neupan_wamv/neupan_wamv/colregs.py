"""
COLREGs (国际海上避碰规则) compliance layer for the NeuPAN USV planner.

Design principle -- DO NOT break NeuPAN's end-to-end (point cloud -> control)
nature: the rules are NOT a control-override state machine. Instead each rule
is translated into *virtual obstacle points* (with velocity) that are appended
to the obstacle cloud fed to NeuPAN. NeuPAN keeps doing its end-to-end
optimization; it just "sees" a rule-shaped obstacle world.

Encounter classification (Rule 13/14/15) from relative bearing + aspect, gated
by CPA/TCPA collision risk. Avoidance is realized through two primitives:

  * no_cross_ahead barrier -- a moving wall ahead of the target's bow, so the
    only feasible side for NeuPAN is astern of the target (pass astern). Covers
    crossing and overtaking.
  * starboard_bias cluster -- virtual points off the own ship's port bow, so
    NeuPAN bears starboard (head-on: pass port-to-port).

As a cautious USV the own ship acts as give-way for every risky target by
default (always_give_way=True). Set it False to honour standard stand-on
(keep course/speed) when the own ship has right of way.
"""

import math

import numpy as np


def wrap(a):
    """Wrap an angle to (-pi, pi]."""
    return (a + math.pi) % (2 * math.pi) - math.pi


class TargetVessel:
    """A tracked target vessel in the world frame."""

    def __init__(self, x, y, vx, vy, name=""):
        self.p = np.array([[x], [y]])
        self.v = np.array([[vx], [vy]])
        self.name = name

    @property
    def speed(self):
        return float(np.hypot(self.v[0, 0], self.v[1, 0]))


# encounter situation labels
HEAD_ON = "head_on"
CROSSING = "crossing"
OVERTAKING = "overtaking"
NO_RISK = "no_risk"


class ColregsLayer:

    def __init__(
        self,
        d_safe: float = 12.0,       # m, DCPA below which a collision risk is declared
        t_horizon: float = 25.0,    # s, only react to risks closer than this in time
        headon_cone_deg: float = 20.0,   # |relative bearing| for head-on
        overtaking_arc_deg: float = 112.5,  # abaft target beam -> overtaking
        barrier_len: float = 14.0,  # m, length of the no-cross-ahead barrier ahead of target
        barrier_lead: float = 1.0,  # m, start the barrier this far ahead of the target
        point_spacing: float = 1.0,  # m, spacing of virtual points along a barrier
        starboard_offset: float = 7.0,   # m, port offset of the head-on starboard wall
        starboard_ahead: float = 6.0,    # m, forward offset of the head-on wall
        always_give_way: bool = True,    # cautious USV: act for every risky target
        keep_range: float = 60.0,        # m, build the keep-clear ring within this range
        keep_radius: float = 6.0,        # m, radius of the keep-clear ring around a target
        n_ring: int = 12,                # number of points on the keep-clear ring
        release_factor: float = 1.8,     # latched encounter releases beyond d_safe*this
    ):
        self.d_safe = d_safe
        self.t_horizon = t_horizon
        self.headon_cone = math.radians(headon_cone_deg)
        self.overtaking_arc = math.radians(overtaking_arc_deg)
        self.barrier_len = barrier_len
        self.barrier_lead = barrier_lead
        self.point_spacing = point_spacing
        self.starboard_offset = starboard_offset
        self.starboard_ahead = starboard_ahead
        self.always_give_way = always_give_way
        self.keep_range = keep_range
        self.keep_radius = keep_radius
        self.n_ring = n_ring
        self.release_range = d_safe * release_factor
        self._engaged = {}  # name -> (situation, give_way), latched to avoid flip-flop

    # ---------------- risk assessment ----------------

    @staticmethod
    def cpa(p_rel, v_rel):
        """Closest point of approach. Returns (dcpa, tcpa)."""
        vv = float((v_rel.T @ v_rel)[0, 0])
        if vv < 1e-6:
            return float(np.linalg.norm(p_rel)), 0.0  # no relative motion
        tcpa = -float((p_rel.T @ v_rel)[0, 0]) / vv
        p_cpa = p_rel + v_rel * tcpa
        return float(np.linalg.norm(p_cpa)), tcpa

    # ---------------- encounter classification ----------------

    def classify(self, own_p, own_psi, own_v, tgt: TargetVessel):
        """Classify the encounter for a single target. Returns (situation, give_way)."""
        p_rel = tgt.p - own_p
        v_rel = tgt.v - own_v
        dcpa, tcpa = self.cpa(p_rel, v_rel)

        if tcpa <= 0.0 or tcpa > self.t_horizon or dcpa > self.d_safe:
            return NO_RISK, False

        # bearing of the target relative to own bow (+ = port/left, - = starboard/right)
        c, s = math.cos(-own_psi), math.sin(-own_psi)
        bx = c * p_rel[0, 0] - s * p_rel[1, 0]
        by = s * p_rel[0, 0] + c * p_rel[1, 0]
        beta = math.atan2(by, bx)

        # aspect: bearing of own ship as seen from the target's bow
        if tgt.speed > 0.2:
            tgt_psi = math.atan2(tgt.v[1, 0], tgt.v[0, 0])
            ct, st = math.cos(-tgt_psi), math.sin(-tgt_psi)
            ox = ct * (-p_rel[0, 0]) - st * (-p_rel[1, 0])
            oy = st * (-p_rel[0, 0]) + ct * (-p_rel[1, 0])
            gamma = math.atan2(oy, ox)            # own ship bearing from target
            heading_diff = abs(wrap(tgt_psi - own_psi))
        else:
            gamma = 0.0
            heading_diff = math.pi  # treat a slow/static target like a reciprocal blocker

        # Rule 13 overtaking: own ship approaches target from abaft its beam
        if abs(beta) < self.overtaking_arc and abs(gamma) > self.overtaking_arc:
            return OVERTAKING, True

        # Rule 14 head-on: target near dead ahead AND reciprocal heading
        if abs(beta) < self.headon_cone and abs(wrap(heading_diff - math.pi)) < math.radians(22.5):
            return HEAD_ON, True

        # Rule 15 crossing: target on starboard -> own is give-way; on port -> stand-on
        give_way = beta < 0.0  # target on starboard side
        return CROSSING, give_way

    # ---------------- maneuver -> virtual points ----------------

    def virtual_points(self, own_state, targets):
        """
        Build COLREGs virtual obstacle points (world frame) + their velocities.

        own_state: (>=4,1) [x, y, psi, u, ...] -- surge u used for own velocity
        targets: list[TargetVessel]

        Returns (points (2,N), velocities (2,N), infos) or (None, None, []) if idle.
        """
        own_p = own_state[0:2].reshape(2, 1)
        own_psi = float(own_state[2, 0])
        u = float(own_state[3, 0]) if own_state.shape[0] > 3 else 0.0
        own_v = np.array([[u * math.cos(own_psi)], [u * math.sin(own_psi)]])

        pts_list, vel_list, infos = [], [], []

        for tgt in targets:
            rng = float(np.linalg.norm(tgt.p - own_p))

            # always keep clear of the hull (low boats are a lidar blind spot,
            # like the buoys) -- a moving keep-clear ring guarantees standoff
            if rng < self.keep_range:
                ring = self._keep_clear_ring(tgt)
                pts_list.append(ring)
                vel_list.append(np.repeat(tgt.v, ring.shape[1], axis=1))

            # latch the encounter: classify once when risk first appears and
            # hold it until the target opens past the release range, so the
            # maneuver does not flip-flop (head_on <-> crossing) when close
            if tgt.name in self._engaged:
                if rng > self.release_range:
                    del self._engaged[tgt.name]
                    situation, give_way = NO_RISK, False
                else:
                    situation, give_way = self._engaged[tgt.name]
            else:
                situation, give_way = self.classify(own_p, own_psi, own_v, tgt)
                if situation != NO_RISK:
                    self._engaged[tgt.name] = (situation, give_way)

            if situation == NO_RISK:
                continue
            if not give_way and not self.always_give_way:
                infos.append((tgt.name, situation, "stand_on"))
                continue  # standard stand-on: keep course/speed, no rule barrier

            if situation == HEAD_ON:
                p, v = self._starboard_bias(own_p, own_psi, tgt)
            else:  # crossing / overtaking -> forbid crossing ahead -> pass astern
                p, v = self._no_cross_ahead(own_p, tgt)

            if p is not None:
                pts_list.append(p)
                vel_list.append(v)
            infos.append((tgt.name, situation, "give_way"))

        if not pts_list:
            return None, None, infos

        return np.hstack(pts_list), np.hstack(vel_list), infos

    def _keep_clear_ring(self, tgt: TargetVessel):
        """A ring of points around the target -> guarantees a standoff radius."""
        ang = np.linspace(0.0, 2 * math.pi, self.n_ring, endpoint=False)
        ring = self.keep_radius * np.vstack([np.cos(ang), np.sin(ang)])
        return tgt.p + ring

    def _no_cross_ahead(self, own_p, tgt: TargetVessel):
        """A moving barrier ahead of the target's bow -> own ship passes astern."""
        if tgt.speed > 0.2:
            heading = tgt.v / tgt.speed
        else:
            # static/slow target: barrier faces the own ship
            d = own_p - tgt.p
            n = float(np.linalg.norm(d))
            heading = d / n if n > 1e-6 else np.array([[1.0], [0.0]])

        n = max(2, int(self.barrier_len / self.point_spacing))
        dists = self.barrier_lead + np.linspace(0.0, self.barrier_len, n)
        pts = tgt.p + heading * dists  # (2, n)
        vel = np.repeat(tgt.v, n, axis=1)
        return pts, vel

    def _starboard_bias(self, own_p, own_psi, tgt: TargetVessel):
        """Virtual cluster off the own port bow -> NeuPAN bears starboard."""
        fwd = np.array([[math.cos(own_psi)], [math.sin(own_psi)]])
        port = np.array([[-math.sin(own_psi)], [math.cos(own_psi)]])
        center = own_p + fwd * self.starboard_ahead + port * self.starboard_offset

        n = 5
        pts = center + port * np.linspace(-1.5, 1.5, n)
        vel = np.repeat(tgt.v, n, axis=1)  # convect with the closing target
        return pts, vel
