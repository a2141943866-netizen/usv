"""Real Gazebo Harmonic 20-250 N open-loop 3-DOF hydrodynamic fidelity calibration.

Measures exact 2.0 s open-loop position prediction RMSE (m), steady surge speed u,
and transient peak bow pitch angle theta_max (deg) across thrust regimes
T in [20, 40, 60, 100, 150, 200, 250] N in bridge_open_calib.sdf.

Compares:
  1. Standard Fossen (no COM offset m23, fossen added-mass Coriolis)
  2. Fossen + COM offset (m23 included, fossen added-mass Coriolis)
  3. Proposed Gazebo-Matched 3-DOF (m23 included, gazebo_legacy Coriolis)

Tests both symmetric surge (T, T) AND asymmetric differential maneuver (T, 0.55*T)
to excite sway-yaw inertial coupling (m23) and added-mass Coriolis forces!
"""

import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Vector3Stamped
from nav_msgs.msg import Odometry
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'src/neupan_wamv') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src/neupan_wamv'))

from neupan.robot import robot as NeupanRobot
from benchmarks.gazebo_harness import GazeboStack, euler_from_quat
from neupan_wamv.pose_history import stamp_to_ns


CONFIG = ROOT / 'src/neupan_wamv/config/planner_usv3dof.yaml'
OUT_DIR = ROOT / 'benchmarks/results/thrust_calib'


def make_models():
    cfg = yaml.safe_load(CONFIG.read_text())['robot']
    # 1. Standard Fossen without COM offset (typical literature simplification)
    c1 = dict(cfg)
    c1['center_of_mass_x'] = 0.0
    c1['center_of_mass_y'] = 0.0
    c1['added_mass_coriolis'] = 'fossen'
    m_fossen_nocom = NeupanRobot(receding=20, step_time=0.1, **c1)

    # 2. Fossen with COM offset
    c2 = dict(cfg)
    c2['added_mass_coriolis'] = 'fossen'
    m_fossen_com = NeupanRobot(receding=20, step_time=0.1, **c2)

    # 3. Proposed Gazebo-Matched 3-DOF (COM offset + gazebo_legacy Coriolis)
    c3 = dict(cfg)
    c3['added_mass_coriolis'] = 'gazebo_legacy'
    m_gz_matched = NeupanRobot(receding=20, step_time=0.1, **c3)
    return {
        'standard_fossen': m_fossen_nocom,
        'fossen_with_com': m_fossen_com,
        'gazebo_matched': m_gz_matched,
    }


def eval_open_loop_rmse(model, samples, t_horizon=2.0):
    """Average 2.0 s open-loop rollout position RMSE across sliding windows."""
    # samples: list of (t, state_6, tl, tr)
    errs = []
    n = len(samples)
    for i in range(n):
        t0, s0, _, _ = samples[i]
        # Find samples up to t0 + t_horizon
        s_pred = s0.reshape(6, 1).copy()
        t_prev = t0
        sq_errs = []
        for j in range(i + 1, n):
            tj, sj, tl, tr = samples[j]
            dt = tj - t_prev
            if dt <= 0 or dt > 0.3:
                break
            # Sub-step integration at 10 ms for clean numerical fidelity
            sub = max(1, int(round(dt / 0.01)))
            h = dt / sub
            u_cmd = np.array([[tl], [tr]], dtype=float)
            for _ in range(sub):
                s_pred = model.usv_motion_model(s_pred, u_cmd, h)
            t_prev = tj
            if tj - t0 > t_horizon + 0.05:
                break
            sq_errs.append(float((s_pred[0, 0] - sj[0]) ** 2 + (s_pred[1, 0] - sj[1]) ** 2))
        if t_prev - t0 >= t_horizon - 0.15 and sq_errs:
            errs.append(math.sqrt(float(np.mean(sq_errs))))
    return float(np.mean(errs)) if errs else float('nan')


class StepCalibNode(Node):
    def __init__(self, tl_cmd, tr_cmd, settle_s=2.0, run_s=10.0):
        super().__init__(
            'thrust_calib_node',
            parameter_overrides=[rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)],
        )
        self.tl_cmd = float(tl_cmd)
        self.tr_cmd = float(tr_cmd)
        self.settle_s = float(settle_s)
        self.run_s = float(run_s)
        self.samples = []
        self.max_pitch_deg = 0.0
        self.start_sim_s = None
        self.done = False
        self.state = None
        self.create_subscription(Odometry, '/wamv/ground_truth/odometry', self._odom_cb, 10)
        self.cmd_pub = self.create_publisher(Vector3Stamped, '/wamv/thrusters/command', 1)
        self.create_timer(0.05, self._tick)

    def _odom_cb(self, msg: Odometry):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        tw = msg.twist.twist
        quat = np.array([q.x, q.y, q.z, q.w], dtype=float)
        n = float(np.linalg.norm(quat))
        if n < 1e-12:
            return
        roll, pitch, yaw = euler_from_quat(quat / n)
        sim_s = stamp_to_ns(msg.header.stamp) * 1e-9
        if self.start_sim_s is None:
            self.start_sim_s = sim_s
        elapsed = sim_s - self.start_sim_s
        self.state = np.array([p.x, p.y, yaw, tw.linear.x, tw.linear.y, tw.angular.z], dtype=float)
        if elapsed >= self.settle_s:
            self.max_pitch_deg = max(self.max_pitch_deg, abs(math.degrees(pitch)))
            self.samples.append((elapsed - self.settle_s, self.state.copy(), self.tl_cmd, self.tr_cmd))

    def _tick(self):
        if self.done or self.start_sim_s is None:
            return
        now = self.get_clock().now()
        elapsed = now.nanoseconds * 1e-9 - self.start_sim_s
        msg = Vector3Stamped()
        msg.header.stamp = now.to_msg()
        if elapsed < self.settle_s:
            msg.vector.x, msg.vector.y = 0.0, 0.0
        elif elapsed <= self.settle_s + self.run_s:
            msg.vector.x, msg.vector.y = self.tl_cmd, self.tr_cmd
        else:
            msg.vector.x, msg.vector.y = 0.0, 0.0
            self.done = True
        self.cmd_pub.publish(msg)


def run_single_thrust(T, mode='diff'):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / f"calib_{mode}_{int(T)}N.json"
    if out_file.exists():
        print(f"[CKPT SKIP] {out_file.name}")
        return json.loads(out_file.read_text())

    tl = float(T)
    tr = float(T) if mode == 'sym' else float(0.60 * T)
    stack = GazeboStack('bridge_open_calib.sdf', enable_vision=False)
    stack.start(OUT_DIR / f"logs_{mode}_{int(T)}N")
    try:
        rclpy.init()
        node = StepCalibNode(tl, tr, settle_s=2.0, run_s=9.0)
        t_wall = time.monotonic()
        while rclpy.ok() and not node.done and (time.monotonic() - t_wall < 90.0):
            rclpy.spin_once(node, timeout_sec=0.05)
        samples = node.samples
        max_pitch = node.max_pitch_deg
        node.destroy_node()
        rclpy.shutdown()
    finally:
        stack.stop()

    models = make_models()
    steady_u = float(np.mean([s[1][3] for s in samples[-15:]])) if len(samples) >= 15 else 0.0
    steady_v = float(np.mean([abs(s[1][4]) for s in samples[-15:]])) if len(samples) >= 15 else 0.0
    steady_r = float(np.mean([abs(s[1][5]) for s in samples[-15:]])) if len(samples) >= 15 else 0.0
    res = {
        'thrust_N': float(T),
        'mode': mode,
        'tl_N': tl,
        'tr_N': tr,
        'num_samples': len(samples),
        'steady_u_mps': round(steady_u, 4),
        'steady_abs_v_mps': round(steady_v, 4),
        'steady_abs_r_rps': round(steady_r, 4),
        'max_pitch_deg': round(float(max_pitch), 3),
        'rmse_2s_standard_fossen_m': round(eval_open_loop_rmse(models['standard_fossen'], samples, 2.0), 4),
        'rmse_2s_fossen_with_com_m': round(eval_open_loop_rmse(models['fossen_with_com'], samples, 2.0), 4),
        'rmse_2s_gazebo_matched_m': round(eval_open_loop_rmse(models['gazebo_matched'], samples, 2.0), 4),
    }
    tmp = out_file.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(res, indent=2))
    os.replace(tmp, out_file)
    print(f"[CKPT SAVED] {out_file.name}: {res}")
    return res


def main():
    thrusts = [20, 40, 60, 100, 150, 200, 250]
    summary = {'sym': [], 'diff': []}
    for mode in ('diff', 'sym'):
        for T in thrusts:
            summary[mode].append(run_single_thrust(T, mode=mode))
    out = ROOT / 'benchmarks/results/thrust_calibration_summary.json'
    out.write_text(json.dumps(summary, indent=2))
    print("DONE THRUST CALIBRATION:", out)


if __name__ == '__main__':
    main()
