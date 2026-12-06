"""
Offline closed-loop test for the NeuPAN usv 3-DOF model (WAM-V).

The boat starts at (0, 0, 0) and follows a straight initial path to (30, 0),
with an obstacle cluster placed near the path that it must avoid. The plant is
simulated with the same Fossen 3-DOF model used by the planner.

Run:
    python3 example/wamv/test_usv3dof.py
"""

import time
from pathlib import Path
import numpy as np

from neupan import neupan
from neupan.geometry import hull_clearance, swept_hull_clearance

CONFIG = str(Path(__file__).resolve().parents[2] / 'src/neupan_wamv/config/planner_usv3dof.yaml')


def make_obstacle_points():
    """
    A buoy-like obstacle cluster centered at (15, 1.2) with radius 0.8 m.
    It overlaps the straight path (hull half width 1.2 m > clearance 0.4 m),
    so the boat must deviate to starboard, while the detour stays within the
    local receding horizon (NeuPAN is a local planner: a fully blocking wall
    wider than the horizon is expected to trigger a safe stop, not a detour).
    """
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    radii = np.array([0.8, 0.5, 0.2] * 8)
    xs = 15.0 + radii * np.cos(angles)
    ys = 1.2 + radii * np.sin(angles)
    return np.vstack([xs, ys])


def main():
    planner = neupan.init_from_yaml(CONFIG)
    robot = planner.robot

    state = np.zeros((6, 1))  # x, y, psi, u, v, r

    # same code path as the ROS node goal callback
    planner.update_initial_path_from_goal(
        start=np.array([[0.0], [0.0], [0.0]]), goal=np.array([[30.0], [0.0], [0.0]]))

    points = make_obstacle_points()

    dt = planner.dt
    max_steps = 600
    solve_times = []
    min_obs_dist = hull_clearance(state, points, robot.vertices)

    for step in range(max_steps):
        tic = time.time()
        action, info = planner(state, points)
        solve_times.append(time.time() - tic)

        if info["arrive"]:
            print(f"[step {step}] arrived at the goal")
            break

        if info["stop"]:
            print(f"[step {step}] planner stop (min distance below threshold)")
            break

        # Record the actual plant input, including for the next first-step rate
        # constraint. In ROS this feedback comes from the publication/guard path.
        planner.set_applied_control(action)
        previous_state = state.copy()
        state = robot.usv_motion_model(state, action, dt)

        d = swept_hull_clearance(previous_state, state, points, robot.vertices)
        min_obs_dist = min(min_obs_dist, d)
        assert d > 0., f'FAILED: hull contact during step {step}, clearance={d:.4f} m'

        if step % 20 == 0:
            print(
                f"step {step:4d} | pos ({state[0,0]:6.2f}, {state[1,0]:6.2f}) "
                f"psi {state[2,0]:5.2f} | u {state[3,0]:5.2f} v {state[4,0]:5.2f} "
                f"r {state[5,0]:5.2f} | thrust L {action[0,0]:7.1f} R {action[1,0]:7.1f} "
                f"| obs dist {d:5.2f} | solve {solve_times[-1]*1000:5.1f} ms"
            )

    goal = np.array([[30.0], [0.0]])
    final_dist = np.linalg.norm(state[0:2] - goal)

    print("\n========== summary ==========")
    print(f"steps:               {step + 1}")
    print(f"arrived:             {info['arrive']}")
    print(f"final dist to goal:  {final_dist:.2f} m")
    print(f"min hull clearance:  {min_obs_dist:.2f} m (swept hull lower bound)")
    print(f"solve time mean/max: {np.mean(solve_times)*1000:.1f} / {np.max(solve_times)*1000:.1f} ms")

    assert info["arrive"] or final_dist < 2.0, "FAILED: did not reach the goal"
    assert min_obs_dist > 0., "FAILED: hull collided with obstacles"
    assert np.mean(solve_times) < 0.1, "FAILED: mean solve time exceeds 0.1 s budget"
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
