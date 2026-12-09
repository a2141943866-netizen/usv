"""Mainstream USV navigation comparison baselines for Ocean Engineering benchmarks.

All controllers share the exact same unified interface:
    reset(start_3x1, goal_3x1, waypoints=None)
    step(state_6x1, obs_world_2xN, obs_vel_2xN, obs_radii_N, obs_groups_N)
        -> (T_left, T_right, info_dict)

Implemented controllers:
  1. ProposedController        -- 10-vertex WAM-V DUNE + Gazebo-matched 3-DOF NRMP (PAN)
  2. MPPI3DOFController        -- GPU/PyTorch vectorized 3-DOF MPPI (Williams et al. 2018;
                                  sampling-based stochastic optimal control w/ full hull)
  3. HOCBFQPController         -- 3-DOF High-Order Control Barrier Function QP safety filter
                                  (Ames et al. 2019; Zeng et al. 2021; safe_control style)
  4. KinematicMPCController    -- Pure 3-DOF kinematic MPC (same 10-vertex DUNE hull,
                                  ignoring sway hydrodynamics & COM offset) + thrust PID
  5. HybridAStarMPCController  -- Classical hierarchical Hybrid A* grid planner +
                                  3-DOF dynamic tracking MPC
"""

import heapq
import math
import time
from pathlib import Path

import cvxpy as cp
import numpy as np
import torch
import yaml

from neupan import neupan
from neupan.obstacles import signed_hull_distances
from neupan.robot import robot as NeupanRobot


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'src/neupan_wamv/config/planner_usv3dof.yaml'


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def load_wamv_robot(config_path=DEFAULT_CONFIG) -> NeupanRobot:
    cfg = yaml.safe_load(Path(config_path).read_text())
    return NeupanRobot(
        receding=cfg.get('receding', 20),
        step_time=cfg.get('step_time', 0.1),
        **cfg['robot'],
    )


def _clamp_and_slew(thrust, prev_thrust, max_thrust=250.0, max_rate=500.0, dt=0.1):
    t = np.clip(np.asarray(thrust, dtype=float).reshape(2), -max_thrust, max_thrust)
    delta = max_rate * dt
    t = np.clip(t, prev_thrust - delta, prev_thrust + delta)
    return t


def _project_point_to_polyline(pos_xy, waypoints_xy):
    """Return closest point on polyline and a lookahead target along it."""
    pts = np.asarray(waypoints_xy, dtype=float)
    if len(pts) == 1:
        return pts[0], pts[0], 0.0
    best_dist = float('inf')
    best_s = 0.0
    cum = np.zeros(len(pts))
    for i in range(len(pts) - 1):
        cum[i + 1] = cum[i] + float(np.linalg.norm(pts[i + 1] - pts[i]))
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        ab = b - a
        l2 = float(np.dot(ab, ab))
        frac = 0.0 if l2 < 1e-12 else float(np.clip(np.dot(pos_xy - a, ab) / l2, 0.0, 1.0))
        proj = a + frac * ab
        d = float(np.linalg.norm(pos_xy - proj))
        if d < best_dist:
            best_dist = d
            best_s = cum[i] + frac * math.sqrt(l2)
    return best_s, cum, pts


def _sample_polyline_at(s_query, cum, pts):
    s = float(np.clip(s_query, 0.0, cum[-1]))
    idx = int(np.searchsorted(cum, s, side='right') - 1)
    idx = max(0, min(idx, len(pts) - 2))
    seg = cum[idx + 1] - cum[idx]
    frac = 0.0 if seg < 1e-12 else (s - cum[idx]) / seg
    p = pts[idx] + frac * (pts[idx + 1] - pts[idx])
    d = pts[idx + 1] - pts[idx]
    yaw = math.atan2(d[1], d[0]) if np.linalg.norm(d) > 1e-9 else 0.0
    return p, yaw


# =============================================================================
# 1. Proposed Controller (10-vertex DUNE + Gazebo-Matched 3-DOF NRMP)
# =============================================================================
class ProposedController:
    name = 'Proposed (DUNE+3-DOF NRMP)'

    def __init__(self, config_path=DEFAULT_CONFIG, ref_speed=1.8, naive_decimation=False, d_max=None):
        self.config_path = str(config_path)
        self.planner = neupan.init_from_yaml(self.config_path)
        self.planner.set_reference_speed(ref_speed)
        if d_max is not None:
            self.planner.update_adjust_parameters(d_max=float(d_max))
        self.ref_speed = ref_speed
        self.naive_decimation = naive_decimation
        self._cruise_q_s = self.planner.adjust_parameters[0].detach().clone()
        self._cruise_p_u = self.planner.adjust_parameters[1].detach().clone()
        self._terminal_active = False
        self.goal = None
        self.prev_thrust = np.zeros(2)

    def reset(self, start, goal, waypoints=None):
        self.goal = np.asarray(goal, dtype=float).reshape(3, 1)
        if waypoints is not None and len(waypoints) >= 2:
            self.planner.update_initial_path_from_waypoints(waypoints)
        else:
            self.planner.update_initial_path_from_goal(
                np.asarray(start, dtype=float).reshape(3, 1), self.goal
            )
        self.planner.reset()
        self.planner.set_applied_control([0.0, 0.0])
        self.prev_thrust = np.zeros(2)
        self._terminal_active = False
        self.planner.update_adjust_parameters(q_s=self._cruise_q_s, p_u=self._cruise_p_u)

    def set_applied_thrust(self, left, right):
        self.prev_thrust = np.array([float(left), float(right)])
        self.planner.set_applied_control(self.prev_thrust)

    def step(self, state, obs_points, obs_vels=None, obs_radii=None, obs_groups=None, give_way=False):
        t0 = time.perf_counter()
        # Terminal hysteresis weights (matching neupan_node.py)
        active = False
        if self.goal is not None and not give_way:
            limit = 6.0 + (2.0 if self._terminal_active else 0.0)
            active = float(np.linalg.norm(self.goal[:2] - state[:2])) <= limit
        if active != self._terminal_active:
            self.planner.update_adjust_parameters(
                q_s=self._cruise_q_s * (4.0 if active else 1.0),
                p_u=self._cruise_p_u * (2.0 if active else 1.0),
            )
            self._terminal_active = active

        pts, vels, radii, groups = obs_points, obs_vels, obs_radii, obs_groups
        if self.naive_decimation and pts is not None and pts.shape[1] > self.planner.dune_max_num:
            idx = np.linspace(0, pts.shape[1] - 1, self.planner.dune_max_num).astype(int)
            pts = pts[:, idx]
            vels = vels[:, idx] if vels is not None else None
            radii = radii[idx] if radii is not None else None
            groups = groups[idx] if groups is not None else None

        try:
            action, info = self.planner(
                state.copy(), pts, vels, point_groups=groups, point_radii=radii
            )
        except Exception as exc:
            # Mirror neupan_node.py L767-770 fail-safe: reset warm-start and hold safe damped thrust
            print(f"[WARN {self.name}] planner failed ({exc}); state={state.ravel().round(3).tolist()} prev={self.prev_thrust.round(1).tolist()}")
            self.planner.reset()
            info = {'arrive': False, 'stop': False, 'solver_error': str(exc)}
            thrust = _clamp_and_slew([0.0, 0.0], self.prev_thrust)
            self.prev_thrust = thrust.copy()
            info['t_total_ms'] = (time.perf_counter() - t0) * 1000.0
            return float(thrust[0]), float(thrust[1]), info

        t_total_ms = (time.perf_counter() - t0) * 1000.0
        if info.get('arrive', False):
            u = float(state[3, 0])
            if abs(u) > 0.1:
                brake = float(np.clip(-100.0 * u, -250.0, 250.0))
                thrust = _clamp_and_slew([brake, brake], self.prev_thrust)
            else:
                thrust = np.zeros(2)
        elif info.get('stop', False):
            thrust = np.zeros(2)
        else:
            thrust = _clamp_and_slew([action[0, 0], action[1, 0]], self.prev_thrust)
        self.prev_thrust = thrust.copy()
        info['t_total_ms'] = t_total_ms
        return float(thrust[0]), float(thrust[1]), info


# =============================================================================
# 2. Mainstream Baseline: GPU/PyTorch Vectorized 3-DOF MPPI
# =============================================================================
class MPPI3DOFController:
    """Sampling-based 3-DOF Model Predictive Path Integral (MPPI) controller.

    Rolls out K parallel stochastic thrust trajectories under the exact
    Gazebo-matched 3-DOF WAM-V dynamics, evaluating full 10-vertex convex-hull
    clearance, path tracking, heading alignment, sway damping, and control effort.
    """

    name = '3-DOF MPPI (GPU)'

    def __init__(
        self,
        config_path=DEFAULT_CONFIG,
        ref_speed=1.8,
        num_samples=1024,
        horizon=24,
        dt=0.1,
        temp_lambda=65.0,
        noise_std=110.0,
        d_safe=1.6,
        device=None,
        seed=42,
    ):
        self.wamv = load_wamv_robot(config_path)
        self.ref_speed = ref_speed
        self.K = int(num_samples)
        self.T = int(horizon)
        self.dt = float(dt)
        self.temp_lambda = float(temp_lambda)
        self.noise_std = float(noise_std)
        self.d_safe = float(d_safe)
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(seed)

        # Precompute dynamics tensors on device
        self.M_inv = torch.tensor(
            np.linalg.inv(self.wamv.mass_matrix), dtype=torch.float32, device=self.device
        )
        self.c11 = float(self.wamv.c11)
        self.c22 = float(self.wamv.c22)
        self.m13 = float(self.wamv.m13)
        self.m23 = float(self.wamv.m23)
        self.du2, self.dv2, self.dr2 = [-float(c) for c in self.wamv.quad_damping]
        self.du1, self.dv1, self.dr1 = [-float(c) for c in self.wamv.linear_damping]
        self.arm = float(self.wamv.thruster_arm)
        self.max_thrust = 250.0
        self.max_rate = 500.0

        # 10-vertex convex hull edges on device for fast exact hull clearance
        verts = torch.tensor(self.wamv.vertices, dtype=torch.float32, device=self.device)  # (2, V)
        edges = torch.roll(verts, -1, dims=1) - verts
        self.verts = verts
        self.edges = edges
        self.edge_len2 = torch.sum(edges * edges, dim=0)  # (V,)

        self.U = torch.zeros((self.T, 2), dtype=torch.float32, device=self.device)
        self.prev_thrust = np.zeros(2)
        self.waypoints_xy = None
        self.goal = None

    def reset(self, start, goal, waypoints=None):
        self.goal = np.asarray(goal, dtype=float).reshape(3, 1)
        if waypoints is not None and len(waypoints) >= 2:
            self.waypoints_xy = np.array(
                [[float(np.ravel(w)[0]), float(np.ravel(w)[1])] for w in waypoints], dtype=float
            )
        else:
            s = np.asarray(start, dtype=float).reshape(-1)
            self.waypoints_xy = np.array([[s[0], s[1]], [self.goal[0, 0], self.goal[1, 0]]], dtype=float)
        self.U.zero_()
        self.prev_thrust = np.zeros(2)

    def set_applied_thrust(self, left, right):
        self.prev_thrust = np.array([float(left), float(right)])

    def _batch_hull_clearance(self, px, py, psi, obs_xy, obs_radii):
        """Exact signed hull distance for (K,) poses against (M, 2) obstacles."""
        # obs_xy: (M, 2); output: (K,) minimum clearance across M obstacles
        c = torch.cos(psi)[:, None]  # (K, 1)
        s = torch.sin(psi)[:, None]
        dx = obs_xy[None, :, 0] - px[:, None]  # (K, M)
        dy = obs_xy[None, :, 1] - py[:, None]
        lx = c * dx + s * dy  # (K, M)
        ly = -s * dx + c * dy
        # (K, M, V)
        vx = self.verts[0][None, None, :]
        vy = self.verts[1][None, None, :]
        ex = self.edges[0][None, None, :]
        ey = self.edges[1][None, None, :]
        ddx = lx[:, :, None] - vx
        ddy = ly[:, :, None] - vy
        frac = torch.clamp((ddx * ex + ddy * ey) / self.edge_len2[None, None, :], 0.0, 1.0)
        dist2 = ((ddx - ex * frac) ** 2 + (ddy - ey * frac) ** 2).min(dim=2).values
        cross = ex * ddy - ey * ddx
        inside = torch.all(cross >= 0.0, dim=2) | torch.all(cross <= 0.0, dim=2)
        signed = torch.where(inside, -torch.sqrt(dist2 + 1e-12), torch.sqrt(dist2 + 1e-12))
        if obs_radii is not None:
            signed = signed - obs_radii[None, :]
        return signed.min(dim=1).values  # (K,)

    @torch.no_grad()
    def step(self, state, obs_points, obs_vels=None, obs_radii=None, obs_groups=None, give_way=False):
        t0 = time.perf_counter()
        s0 = np.asarray(state, dtype=float).reshape(-1)
        dist_goal = float(np.linalg.norm(self.goal[:2, 0] - s0[:2]))
        if dist_goal < 1.5 and math.hypot(s0[3], s0[4]) < 0.15 and abs(s0[5]) < 0.1:
            return 0.0, 0.0, {'arrive': True, 'stop': False, 't_total_ms': (time.perf_counter() - t0) * 1000.0}

        # Reference targets along polyline for horizon
        s_now, cum, pts = _project_point_to_polyline(s0[:2], self.waypoints_xy)
        ref_xy = np.zeros((self.T, 2), dtype=np.float32)
        ref_psi = np.zeros(self.T, dtype=np.float32)
        ref_u = np.full(self.T, self.ref_speed, dtype=np.float32)
        for t in range(self.T):
            s_t = s_now + (t + 1) * self.ref_speed * self.dt
            p_t, yaw_t = _sample_polyline_at(s_t, cum, pts)
            ref_xy[t] = p_t
            ref_psi[t] = yaw_t
            if s_t >= cum[-1] - 0.1:
                ref_u[t] = 0.0
        ref_xy_t = torch.tensor(ref_xy, device=self.device)
        ref_psi_t = torch.tensor(ref_psi, device=self.device)
        ref_u_t = torch.tensor(ref_u, device=self.device)

        # Subselect up to 80 closest obstacle points to keep MPPI < 25 ms even on CPU
        obs_t = None
        obs_v_t = None
        obs_r_t = None
        if obs_points is not None and obs_points.shape[1] > 0:
            d2 = np.sum((obs_points - s0[:2, None]) ** 2, axis=0)
            m = min(80, obs_points.shape[1])
            keep = np.argpartition(d2, m - 1)[:m]
            obs_t = torch.tensor(obs_points[:, keep].T, dtype=torch.float32, device=self.device)
            if obs_vels is not None:
                obs_v_t = torch.tensor(obs_vels[:, keep].T, dtype=torch.float32, device=self.device)
            if obs_radii is not None:
                obs_r_t = torch.tensor(obs_radii[keep], dtype=torch.float32, device=self.device)

        # Warm-start shift
        self.U[:-1] = self.U[1:].clone()
        self.U[-1] = self.U[-2]

        # Sample smooth correlated perturbations
        eps = torch.randn((self.K, self.T, 2), generator=self.rng, device=self.device) * self.noise_std
        # Temporal low-pass filter on noise for smooth thrust rollouts
        for t in range(1, self.T):
            eps[:, t, :] = 0.55 * eps[:, t - 1, :] + 0.45 * eps[:, t, :]
        U_samp = torch.clamp(self.U[None, :, :] + eps, -self.max_thrust, self.max_thrust)

        # Enforce slew-rate bound along each rollout
        prev = torch.tensor(self.prev_thrust, dtype=torch.float32, device=self.device).expand(self.K, 2)
        delta_max = self.max_rate * self.dt
        for t in range(self.T):
            U_samp[:, t, :] = torch.clamp(U_samp[:, t, :], prev - delta_max, prev + delta_max)
            prev = U_samp[:, t, :]

        # Rollout 3-DOF Gazebo-matched dynamics
        x = torch.full((self.K,), float(s0[0]), dtype=torch.float32, device=self.device)
        y = torch.full((self.K,), float(s0[1]), dtype=torch.float32, device=self.device)
        psi = torch.full((self.K,), float(s0[2]), dtype=torch.float32, device=self.device)
        u = torch.full((self.K,), float(s0[3]), dtype=torch.float32, device=self.device)
        v = torch.full((self.K,), float(s0[4]), dtype=torch.float32, device=self.device)
        r = torch.full((self.K,), float(s0[5]), dtype=torch.float32, device=self.device)

        costs = torch.zeros(self.K, dtype=torch.float32, device=self.device)
        d_safe = self.d_safe
        d_hard = 0.35

        for t in range(self.T):
            Tl = U_samp[:, t, 0]
            Tr = U_samp[:, t, 1]
            fx = Tl + Tr + self.c22 * v * r + self.m23 * r * r - self.du2 * torch.abs(u) * u - self.du1 * u
            fy = -self.c11 * u * r - self.m13 * r * r - self.dv2 * torch.abs(v) * v - self.dv1 * v
            mz = (
                self.arm * (Tr - Tl)
                - (self.c22 - self.c11) * u * v
                - self.m23 * u * r
                + self.m13 * v * r
                - self.dr2 * torch.abs(r) * r
                - self.dr1 * r
            )
            forces = torch.stack((fx, fy, mz), dim=1)  # (K, 3)
            acc = forces @ self.M_inv.T
            c_p, s_p = torch.cos(psi), torch.sin(psi)
            x = x + (u * c_p - v * s_p) * self.dt
            y = y + (u * s_p + v * c_p) * self.dt
            psi = psi + r * self.dt
            u = torch.clamp(u + acc[:, 0] * self.dt, -2.5, 2.5)
            v = v + acc[:, 1] * self.dt
            r = torch.clamp(r + acc[:, 2] * self.dt, -0.8, 0.8)

            # Tracking + speed + sway + control costs
            pos_err2 = (x - ref_xy_t[t, 0]) ** 2 + (y - ref_xy_t[t, 1]) ** 2
            ang_diff = torch.atan2(torch.sin(psi - ref_psi_t[t]), torch.cos(psi - ref_psi_t[t]))
            w_term = 3.0 if dist_goal < 6.0 else 1.0
            costs += w_term * (4.5 * pos_err2 + 2.5 * ang_diff ** 2)
            costs += 2.5 * (u - ref_u_t[t]) ** 2 + 3.0 * v ** 2
            costs += 0.12 * ((Tl / self.max_thrust) ** 2 + (Tr / self.max_thrust) ** 2)

            if obs_t is not None:
                obs_cur = obs_t if obs_v_t is None else obs_t + obs_v_t * ((t + 1) * self.dt)
                clr = self._batch_hull_clearance(x, y, psi, obs_cur, obs_r_t)
                costs += 35.0 * torch.relu(d_safe - clr) ** 2
                costs += 450.0 * torch.relu(d_hard - clr) ** 2
                costs += 2500.0 * torch.relu(-clr)

        # Importance weights
        beta = torch.min(costs)
        w = torch.exp(-(costs - beta) / self.temp_lambda)
        w = w / (torch.sum(w) + 1e-12)
        self.U = torch.sum(w[:, None, None] * U_samp, dim=0)
        cmd = self.U[0].detach().cpu().numpy()
        thrust = _clamp_and_slew(cmd, self.prev_thrust, self.max_thrust, self.max_rate, self.dt)
        self.prev_thrust = thrust.copy()
        t_total_ms = (time.perf_counter() - t0) * 1000.0
        return float(thrust[0]), float(thrust[1]), {'arrive': False, 'stop': False, 't_total_ms': t_total_ms}


# =============================================================================
# 3. Mainstream Baseline: 3-DOF High-Order CBF-QP Safety Filter
# =============================================================================
class HOCBFQPController:
    """3-DOF LOS Tracking + High-Order Control Barrier Function QP (HOCBF-QP).

    Represents the mainstream safety-critical marine control paradigm in
    Ocean Engineering (Ames et al. 2019; Zeng et al. 2021; safe_control),
    filtering nominal 3-DOF tracking thrust through relative-degree-2 barrier
    constraints on surrounding obstacle points.
    """

    name = '3-DOF HOCBF-QP'

    def __init__(self, config_path=DEFAULT_CONFIG, ref_speed=1.8, envelope_mode='ellipsoid'):
        self.wamv = load_wamv_robot(config_path)
        self.ref_speed = ref_speed
        self.dt = 0.1
        self.max_thrust = 250.0
        self.max_rate = 500.0
        self.envelope_mode = envelope_mode
        # Conservative circular envelope (R=2.985m) vs tight body-aligned ellipsoid (a=2.77m, b=1.21m)
        self.r_circ = float(np.max(np.linalg.norm(self.wamv.vertices, axis=0)))
        self.ellip_a = 2.78
        self.ellip_b = 1.22
        self.safety_margin = 0.35
        self.alpha1 = 1.4
        self.alpha2 = 1.8
        self.prev_thrust = np.zeros(2)
        self.waypoints_xy = None
        self.goal = None

    def reset(self, start, goal, waypoints=None):
        self.goal = np.asarray(goal, dtype=float).reshape(3, 1)
        if waypoints is not None and len(waypoints) >= 2:
            self.waypoints_xy = np.array(
                [[float(np.ravel(w)[0]), float(np.ravel(w)[1])] for w in waypoints], dtype=float
            )
        else:
            s = np.asarray(start, dtype=float).reshape(-1)
            self.waypoints_xy = np.array([[s[0], s[1]], [self.goal[0, 0], self.goal[1, 0]]], dtype=float)
        self.prev_thrust = np.zeros(2)

    def set_applied_thrust(self, left, right):
        self.prev_thrust = np.array([float(left), float(right)])

    def _nominal_thrust(self, s):
        x, y, psi, u, v, r = s
        s_now, cum, pts = _project_point_to_polyline(np.array([x, y]), self.waypoints_xy)
        dist_goal = float(np.linalg.norm(self.goal[:2, 0] - np.array([x, y])))
        lookahead = 4.5 if dist_goal > 6.0 else max(1.5, 0.7 * dist_goal)
        target_p, _ = _sample_polyline_at(s_now + lookahead, cum, pts)
        psi_d = math.atan2(target_p[1] - y, target_p[0] - x)
        e_psi = wrap_angle(psi_d - psi)
        u_d = self.ref_speed * min(1.0, dist_goal / 5.0) * max(0.25, math.cos(e_psi))
        # Surge and yaw PD with hydrodynamic drag feedforward
        du2 = -self.wamv.quad_damping[0]
        F_surge = du2 * abs(u_d) * u_d + 140.0 * (u_d - u)
        M_yaw = 240.0 * e_psi - 180.0 * r
        arm = self.wamv.thruster_arm
        Tl = 0.5 * (F_surge - M_yaw / arm)
        Tr = 0.5 * (F_surge + M_yaw / arm)
        return np.clip(np.array([Tl, Tr]), -self.max_thrust, self.max_thrust)

    def step(self, state, obs_points, obs_vels=None, obs_radii=None, obs_groups=None, give_way=False):
        t0 = time.perf_counter()
        s = np.asarray(state, dtype=float).reshape(-1)
        x, y, psi, u, v, r = s
        dist_goal = float(np.linalg.norm(self.goal[:2, 0] - np.array([x, y])))
        if dist_goal < 1.5 and math.hypot(u, v) < 0.15 and abs(r) < 0.1:
            return 0.0, 0.0, {'arrive': True, 'stop': False, 't_total_ms': (time.perf_counter() - t0) * 1000.0}

        u_nom = self._nominal_thrust(s)
        if obs_points is None or obs_points.shape[1] == 0:
            thrust = _clamp_and_slew(u_nom, self.prev_thrust, self.max_thrust, self.max_rate, self.dt)
            self.prev_thrust = thrust.copy()
            return float(thrust[0]), float(thrust[1]), {'arrive': False, 'stop': False, 't_total_ms': (time.perf_counter() - t0) * 1000.0}

        # Select 12 nearest obstacles for active HOCBF constraints
        d2 = np.sum((obs_points - s[:2, None]) ** 2, axis=0)
        m = min(12, obs_points.shape[1])
        idx = np.argpartition(d2, m - 1)[:m]
        near_pts = obs_points[:, idx]
        near_rad = np.zeros(m) if obs_radii is None else obs_radii[idx]
        near_vel = np.zeros((2, m)) if obs_vels is None else obs_vels[:, idx]

        # Control-affine acceleration model at current state: nu_dot = f0 + G_u @ u_ctrl
        f0_full, _, Ju = self.wamv.usv_dynamics_np(s.reshape(6, 1), np.zeros((2, 1)))
        f0_nu = f0_full[3:, 0]  # [u_dot0, v_dot0, r_dot0]
        G_nu = Ju[3:, :]  # (3, 2)

        c, si = math.cos(psi), math.sin(psi)
        vx_w = u * c - v * si
        vy_w = u * si + v * c
        # World acceleration: a_w = R * [u_dot, v_dot] + r * [-vy_w, vx_w]
        R2 = np.array([[c, -si], [si, c]])
        a0_w = R2 @ f0_nu[:2] + np.array([-r * vy_w, r * vx_w])
        G_w = R2 @ G_nu[:2, :]  # (2, 2) maps thrust -> world XY accel

        u_var = cp.Variable(2)
        slack = cp.Variable(m, nonneg=True)
        delta_max = self.max_rate * self.dt
        lo = np.maximum(-self.max_thrust, self.prev_thrust - delta_max)
        hi = np.minimum(self.max_thrust, self.prev_thrust + delta_max)
        cons = [u_var >= lo, u_var <= hi]

        # Build relative-degree-2 HOCBF for each nearby obstacle using effective directional radius
        for i in range(m):
            p_obs = near_pts[:, i]
            v_obs = near_vel[:, i]
            dx_w = x - p_obs[0]
            dy_w = y - p_obs[1]
            # Body-frame bearing determines directional envelope radius for ellipsoid mode
            bx = c * (-dx_w) + si * (-dy_w)
            by = -si * (-dx_w) + c * (-dy_w)
            ang = math.atan2(by, bx)
            if self.envelope_mode == 'circle':
                r_eff = self.r_circ + self.safety_margin + float(near_rad[i])
            else:
                # Tight body-oriented ellipsoid radius along obstacle bearing
                r_ell = (self.ellip_a * self.ellip_b) / math.hypot(
                    self.ellip_b * math.cos(ang), self.ellip_a * math.sin(ang)
                )
                r_eff = r_ell + self.safety_margin + float(near_rad[i])

            rel_p = np.array([dx_w, dy_w])
            rel_v = np.array([vx_w - v_obs[0], vy_w - v_obs[1]])
            h = float(np.dot(rel_p, rel_p) - r_eff ** 2)
            h_dot = float(2.0 * np.dot(rel_p, rel_v))
            # h_ddot = 2 * ||rel_v||^2 + 2 * rel_p^T (a0_w + G_w u)
            Lg = 2.0 * (rel_p @ G_w)
            Lf2 = float(2.0 * np.dot(rel_v, rel_v) + 2.0 * np.dot(rel_p, a0_w))
            # HOCBF: Lf2 + Lg u + (a1 + a2) h_dot + a1*a2*h >= -slack
            rhs = -(Lf2 + (self.alpha1 + self.alpha2) * h_dot + self.alpha1 * self.alpha2 * h)
            cons.append(Lg @ u_var + slack[i] >= rhs)

        obj = cp.Minimize(cp.sum_squares(u_var - u_nom) + 5e4 * cp.sum_squares(slack))
        prob = cp.Problem(obj, cons)
        try:
            prob.solve(solver=cp.ECOS, max_iters=80)
            cmd = u_var.value if u_var.value is not None else u_nom
        except Exception:
            cmd = u_nom

        thrust = _clamp_and_slew(cmd, self.prev_thrust, self.max_thrust, self.max_rate, self.dt)
        self.prev_thrust = thrust.copy()
        t_total_ms = (time.perf_counter() - t0) * 1000.0
        return float(thrust[0]), float(thrust[1]), {'arrive': False, 'stop': False, 't_total_ms': t_total_ms}


# =============================================================================
# 4. Baseline: Pure Kinematic MPC (10-vertex DUNE hull, ignores 3-DOF dynamics)
# =============================================================================
class KinematicMPCController:
    """Pure 3-DOF kinematic MPC with the exact same 10-vertex WAM-V DUNE hull,
    followed by a low-level surge/yaw thrust PID allocator.

    Directly isolates the failure of ignoring sway inertia, quadratic drag,
    and longitudinal COM offset (m23) during oblique bridge entry & cross-current.
    """

    name = 'Kinematic MPC'

    def __init__(self, config_path=DEFAULT_CONFIG, ref_speed=1.8, d_max=None):
        cfg = yaml.safe_load(Path(config_path).read_text())
        kin_robot = dict(
            kinematics='diff',
            vertices=cfg['robot']['vertices'],
            max_speed=[2.5, 0.8],
            max_acce=[1.5, 0.8],
            name='usv_kinematic',
        )
        self.planner = neupan(
            receding=cfg.get('receding', 20),
            step_time=cfg.get('step_time', 0.1),
            ref_speed=ref_speed,
            device='cpu',
            collision_threshold=-1.0,
            robot_kwargs=kin_robot,
            ipath_kwargs=cfg['ipath'],
            pan_kwargs=cfg['pan'],
            adjust_kwargs=cfg['adjust'],
            train_kwargs={},
        )
        if d_max is not None:
            self.planner.update_adjust_parameters(d_max=float(d_max))
        self.wamv = load_wamv_robot(config_path)
        self.prev_thrust = np.zeros(2)
        self.goal = None

    def reset(self, start, goal, waypoints=None):
        self.goal = np.asarray(goal, dtype=float).reshape(3, 1)
        if waypoints is not None and len(waypoints) >= 2:
            self.planner.update_initial_path_from_waypoints(waypoints)
        else:
            self.planner.update_initial_path_from_goal(
                np.asarray(start, dtype=float).reshape(3, 1), self.goal
            )
        self.planner.reset()
        self.prev_thrust = np.zeros(2)

    def set_applied_thrust(self, left, right):
        self.prev_thrust = np.array([float(left), float(right)])

    def step(self, state, obs_points, obs_vels=None, obs_radii=None, obs_groups=None, give_way=False):
        t0 = time.perf_counter()
        s = np.asarray(state, dtype=float).reshape(-1)
        pose_3x1 = s[:3].reshape(3, 1)
        try:
            action, info = self.planner(
                pose_3x1, obs_points, obs_vels, point_groups=obs_groups, point_radii=obs_radii
            )
        except Exception as exc:
            self.planner.reset()
            thrust = _clamp_and_slew([0.0, 0.0], self.prev_thrust)
            self.prev_thrust = thrust.copy()
            return float(thrust[0]), float(thrust[1]), {'arrive': False, 'stop': False, 'solver_error': str(exc), 't_total_ms': (time.perf_counter() - t0) * 1000.0}
        u_meas, r_meas = float(s[3]), float(s[5])
        if info.get('arrive', False):
            brake = float(np.clip(-100.0 * u_meas, -250.0, 250.0)) if abs(u_meas) > 0.1 else 0.0
            thrust = _clamp_and_slew([brake, brake], self.prev_thrust)
        else:
            v_cmd, w_cmd = float(action[0, 0]), float(action[1, 0])
            # Low-level velocity-to-thrust allocator (unaware of sway / m23 coupling)
            F_surge = 160.0 * (v_cmd - u_meas) + 6.23 * abs(v_cmd) * v_cmd
            M_yaw = 420.0 * (w_cmd - r_meas)
            arm = self.wamv.thruster_arm
            Tl = 0.5 * (F_surge - M_yaw / arm)
            Tr = 0.5 * (F_surge + M_yaw / arm)
            thrust = _clamp_and_slew([Tl, Tr], self.prev_thrust)
        self.prev_thrust = thrust.copy()
        info['t_total_ms'] = (time.perf_counter() - t0) * 1000.0
        return float(thrust[0]), float(thrust[1]), info


# =============================================================================
# 5. Baseline: Classical Hierarchical Hybrid A* + 3-DOF Tracking MPC
# =============================================================================
class HybridAStarMPCController:
    """Classical two-stage maritime architecture:
      Frontend: 2D grid Hybrid A* search on inflated occupancy map (re-plans every 1.0 s)
      Backend:  3-DOF dynamic tracking MPC (obstacle-free tracking mode)
    """

    name = 'Hybrid A* + Tracking MPC'

    def __init__(self, config_path=DEFAULT_CONFIG, ref_speed=1.8, replan_interval=10):
        cfg = yaml.safe_load(Path(config_path).read_text())
        cfg['pan']['nrmp_max_num'] = 0
        cfg['pan']['dune_max_num'] = 0
        self.tracker = neupan(
            receding=cfg.get('receding', 20),
            step_time=cfg.get('step_time', 0.1),
            ref_speed=ref_speed,
            device='cpu',
            collision_threshold=-1.0,
            robot_kwargs=cfg['robot'],
            ipath_kwargs=cfg['ipath'],
            pan_kwargs=cfg['pan'],
            adjust_kwargs=cfg['adjust'],
            train_kwargs={},
        )
        self.replan_interval = int(replan_interval)
        self.step_count = 0
        self.grid_res = 0.5
        self.inflate_radius = 1.65  # half-width 1.21 m + 0.44 m safety margin
        self.prev_thrust = np.zeros(2)
        self.goal = None

    def reset(self, start, goal, waypoints=None):
        self.goal = np.asarray(goal, dtype=float).reshape(3, 1)
        self.tracker.update_initial_path_from_goal(
            np.asarray(start, dtype=float).reshape(3, 1), self.goal
        )
        self.tracker.reset()
        self.tracker.set_applied_control([0.0, 0.0])
        self.prev_thrust = np.zeros(2)
        self.step_count = 0

    def set_applied_thrust(self, left, right):
        self.prev_thrust = np.array([float(left), float(right)])
        self.tracker.set_applied_control(self.prev_thrust)

    def _plan_hybrid_astar(self, start_xy_psi, goal_xy, obs_points):
        """Lightweight kinematic Hybrid A* search over (x, y, heading_bin)."""
        res = self.grid_res
        step_len = 1.4
        turn_angles = (-0.28, -0.14, 0.0, 0.14, 0.28)
        n_bins = 16
        sx, sy, spsi = start_xy_psi
        gx, gy = goal_xy

        # Build inflated obstacle spatial set
        obs_xy = None
        if obs_points is not None and obs_points.shape[1] > 0:
            obs_xy = obs_points.T  # (N, 2)
        r_inf2 = self.inflate_radius ** 2

        def is_free(px, py):
            if obs_xy is None:
                return True
            d2 = np.sum((obs_xy - np.array([px, py])) ** 2, axis=1)
            return float(np.min(d2)) > r_inf2

        def key(px, py, psi):
            b = int(round((wrap_angle(psi) + math.pi) / (2 * math.pi) * n_bins)) % n_bins
            return (int(round(px / res)), int(round(py / res)), b)

        start_key = key(sx, sy, spsi)
        pq = [(math.hypot(gx - sx, gy - sy), 0.0, sx, sy, spsi, start_key)]
        came_from = {}
        g_score = {start_key: 0.0}
        state_of = {start_key: (sx, sy, spsi)}
        best_key = start_key
        best_h = math.hypot(gx - sx, gy - sy)

        expansions = 0
        max_exp = 900
        while pq and expansions < max_exp:
            _, g, cx, cy, cpsi, ck = heapq.heappop(pq)
            expansions += 1
            h_cur = math.hypot(gx - cx, gy - cy)
            if h_cur < best_h:
                best_h = h_cur
                best_key = ck
            if h_cur < 2.2:
                best_key = ck
                break
            for dpsi in turn_angles:
                npsi = wrap_angle(cpsi + dpsi)
                nx = cx + step_len * math.cos(npsi)
                ny = cy + step_len * math.sin(npsi)
                if abs(ny) > 18.0 or nx < min(sx, gx) - 5.0 or nx > max(sx, gx) + 5.0:
                    continue
                if not is_free(nx, ny):
                    continue
                nk = key(nx, ny, npsi)
                ng = g + step_len * (1.0 + 0.6 * abs(dpsi))
                if ng < g_score.get(nk, float('inf')):
                    g_score[nk] = ng
                    came_from[nk] = ck
                    state_of[nk] = (nx, ny, npsi)
                    heapq.heappush(pq, (ng + math.hypot(gx - nx, gy - ny), ng, nx, ny, npsi, nk))

        path = []
        cur = best_key
        while cur in came_from:
            px, py, ppsi = state_of[cur]
            path.append(np.array([[px], [py], [ppsi]]))
            cur = came_from[cur]
        path.append(np.array([[sx], [sy], [spsi]]))
        path.reverse()
        if math.hypot(path[-1][0, 0] - gx, path[-1][1, 0] - gy) > 1.0:
            path.append(self.goal.copy())
        return path

    def step(self, state, obs_points, obs_vels=None, obs_radii=None, obs_groups=None, give_way=False):
        t0 = time.perf_counter()
        s = np.asarray(state, dtype=float).reshape(-1)
        if self.step_count % self.replan_interval == 0 and obs_points is not None and obs_points.shape[1] > 0:
            if float(np.linalg.norm(self.goal[:2, 0] - s[:2])) > 4.0:
                wps = self._plan_hybrid_astar((s[0], s[1], s[2]), self.goal[:2, 0], obs_points)
                if len(wps) >= 2:
                    self.tracker.update_initial_path_from_waypoints(wps)
                    self.tracker.reset()
        self.step_count += 1

        try:
            action, info = self.tracker(state.copy(), None)
        except Exception as exc:
            self.tracker.reset()
            thrust = _clamp_and_slew([0.0, 0.0], self.prev_thrust)
            self.prev_thrust = thrust.copy()
            return float(thrust[0]), float(thrust[1]), {'arrive': False, 'stop': False, 'solver_error': str(exc), 't_total_ms': (time.perf_counter() - t0) * 1000.0}
        if info.get('arrive', False):
            u = float(s[3])
            brake = float(np.clip(-100.0 * u, -250.0, 250.0)) if abs(u) > 0.1 else 0.0
            thrust = _clamp_and_slew([brake, brake], self.prev_thrust)
        else:
            thrust = _clamp_and_slew([action[0, 0], action[1, 0]], self.prev_thrust)
        self.prev_thrust = thrust.copy()
        info['t_total_ms'] = (time.perf_counter() - t0) * 1000.0
        return float(thrust[0]), float(thrust[1]), info
