"""Headless Gazebo Harmonic + ROS 2 Jazzy closed-loop benchmark harness.

Launches real Gazebo Harmonic physics (1 ms ODE + graded buoyancy + hydrodynamics
+ 16-beam 3D GPU LiDAR + RGB-D camera), ros_gz_bridge, thrust_guard, and
vision_detector, runs any controller/ablation in real closed loop, injects
optional spatially/temporally varying bridge cross-currents via /ocean_current,
and independently certifies physical clearance using neupan/geometry.py.
"""

from collections import deque
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import Vector3, Vector3Stamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2 as pc2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'src/neupan_wamv') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src/neupan_wamv'))

from neupan.geometry import (
    hull_clearance,
    polygon_clearance,
    swept_hull_clearance,
    swept_polygon_clearance,
)
from neupan_wamv.colregs import ColregsLayer, TargetVessel
from neupan_wamv.lidar_filter import filter_3d_pointcloud_world
from neupan_wamv.obstacle_memory import StaticObstacleMemory
from neupan_wamv.pose_history import PoseHistory, stamp_to_ns
from neupan_wamv.tracking import align_targets, associate_points, target_from_odometry


TARGET_HULL_VERTS = np.array([
    [-2.0, 2.0, 2.0, -2.0],
    [-0.8, -0.8, 0.8, 0.8],
], dtype=float)


def box_polygon(cx, cy, sx, sy):
    hx, hy = sx / 2.0, sy / 2.0
    return np.array([
        [cx - hx, cx + hx, cx + hx, cx - hx],
        [cy - hy, cy - hy, cy + hy, cy + hy],
    ], dtype=float)


def euler_from_quat(q):
    x, y, z, w = q
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny, cosy)
    return roll, pitch, yaw


# Exact static geometry definitions matching the SDF worlds for independent clearance certification
SCENARIOS = {
    'S1': {
        'world': 'bridge_span_s1.sdf',
        'start': [0.0, -3.2, 0.0],
        'goal': [46.0, 0.0, 0.0],
        'waypoints': [[0.0, -3.2, 0.0], [18.0, 0.0, 0.0], [32.0, 0.0, 0.0], [46.0, 0.0, 0.0]],
        'bridge_x': 25.0,
        'piers': [
            box_polygon(25.0, 4.5, 6.0, 4.0),
            box_polygon(25.0, -4.5, 6.0, 4.0),
            box_polygon(25.0, 16.5, 6.0, 20.0),
            box_polygon(25.0, -16.5, 6.0, 20.0),
        ],
        'buoys': [(11.5, -2.6, 0.3), (36.5, 1.4, 0.3)],
        'target_topics': [],
        'max_sim_time': 65.0,
    },
    'S2': {
        'world': 'bridge_scurve_s2.sdf',
        'start': [0.0, 0.0, 0.0],
        'goal': [56.0, 0.0, 0.0],
        'waypoints': [[0.0, 0.0, 0.0], [20.0, 2.2, 0.0], [42.0, -2.2, 0.0], [56.0, 0.0, 0.0]],
        'bridge_x': 31.0,
        'piers': [
            box_polygon(20.0, 14.9, 5.0, 20.0),
            box_polygon(20.0, -10.5, 5.0, 20.0),
            box_polygon(42.0, 10.5, 5.0, 20.0),
            box_polygon(42.0, -14.9, 5.0, 20.0),
        ],
        'buoys': [(11.0, -0.3, 0.3), (31.0, 1.5, 0.3)],
        'target_topics': [],
        'max_sim_time': 85.0,
    },
    'S3': {
        'world': 'bridge_multi_vessel_s3.sdf',
        'start': [0.0, 0.0, 0.0],
        'goal': [64.0, 0.0, 0.0],
        'waypoints': [[0.0, 0.0, 0.0], [44.0, 0.0, 0.0], [58.0, 0.0, 0.0], [64.0, 0.0, 0.0]],
        'bridge_x': 52.0,
        'piers': [
            box_polygon(52.0, 14.0, 6.0, 20.0),
            box_polygon(52.0, -14.0, 6.0, 20.0),
        ],
        'buoys': [(14.0, 1.3, 0.3)],
        'target_topics': [
            '/target_vessel_1/odometry',
            '/target_vessel_2/odometry',
            '/target_vessel_3/odometry',
        ],
        'max_sim_time': 105.0,
    },
}


class GazeboStack:
    """Manages Gazebo Harmonic + ros_gz_bridge + clock + thrust_guard + vision."""

    def __init__(self, world_file, enable_vision=True, domain_id=84):
        self.world_file = world_file
        self.enable_vision = enable_vision
        self.domain_id = domain_id
        self.procs = []

    def _base_env(self):
        env = os.environ.copy()
        env.pop('DISPLAY', None)
        env.pop('WAYLAND_DISPLAY', None)
        env.pop('LIBGL_ALWAYS_SOFTWARE', None)
        env['ROS_DOMAIN_ID'] = str(self.domain_id)
        env['RMW_IMPLEMENTATION'] = 'rmw_fastrtps_cpp'
        env['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'SYSTEM_DEFAULT'
        dds_xml = ROOT / 'src/neupan_wamv/config/dds_shm_only.xml'
        if dds_xml.exists():
            env['FASTRTPS_DEFAULT_PROFILES_FILE'] = str(dds_xml)
        env['OMP_NUM_THREADS'] = '2'
        env['LP_NUM_THREADS'] = '2'
        env['GZ_SIM_RESOURCE_PATH'] = str(ROOT / 'src/wamv_gz/models')
        nvidia_egl = Path('/usr/share/glvnd/egl_vendor.d/10_nvidia.json')
        if nvidia_egl.exists():
            env['__EGL_VENDOR_LIBRARY_FILENAMES'] = str(nvidia_egl)
        env['PYTHONPATH'] = f"{ROOT}:{ROOT / 'src/neupan_wamv'}:{env.get('PYTHONPATH', '')}"
        return env

    def _spawn(self, cmd, log_path):
        f = open(log_path, 'wb')
        p = subprocess.Popen(
            ['bash', '-lc', cmd],
            env=self._base_env(),
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.procs.append((p, f))
        return p

    @staticmethod
    def cleanup_stale():
        for pat in (
            'gz sim -s',
            'parameter_bridge',
            'neupan_wamv.thrust_guard',
            'neupan_wamv.vision_detector_node',
        ):
            subprocess.run(['pkill', '-9', '-f', pat], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(0.8)

    def start(self, log_dir):
        self.cleanup_stale()
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        ros_setup = f"source /opt/ros/jazzy/setup.bash && source {ROOT}/install/setup.bash"
        world_path = ROOT / 'src/wamv_gz/worlds' / self.world_file
        self._spawn(
            f"{ros_setup} && gz sim -s --headless-rendering -r -v 2 {world_path}",
            log_dir / 'gz_sim.log',
        )
        time.sleep(3.0)
        bridge_args = ' '.join([
            "'/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'",
            "'/model/wamv/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry'",
            "'/model/target_vessel_1/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry'",
            "'/model/target_vessel_2/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry'",
            "'/model/target_vessel_3/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry'",
            "'/ocean_current@geometry_msgs/msg/Vector3]gz.msgs.Vector3d'",
            "'/model/wamv/joint/left_engine_propeller_joint/cmd_thrust@std_msgs/msg/Float64]gz.msgs.Double'",
            "'/model/wamv/joint/right_engine_propeller_joint/cmd_thrust@std_msgs/msg/Float64]gz.msgs.Double'",
            "'/world/wamv_world/model/wamv/link/wamv/base_link/sensor/front_camera_sensor/image@sensor_msgs/msg/Image[gz.msgs.Image'",
            "'/world/wamv_world/model/wamv/link/wamv/base_link/sensor/front_camera_sensor/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo'",
            "'/world/wamv_world/model/wamv/link/wamv/base_link/sensor/front_camera_sensor/depth_image@sensor_msgs/msg/Image[gz.msgs.Image'",
            "'/world/wamv_world/model/wamv/link/wamv/base_link/sensor/lidar_wamv_sensor/scan/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked'",
        ])
        remaps = ' '.join([
            "-r /model/wamv/odometry:=/wamv/ground_truth/odometry",
            "-r /model/target_vessel_1/odometry:=/target_vessel_1/odometry",
            "-r /model/target_vessel_2/odometry:=/target_vessel_2/odometry",
            "-r /model/target_vessel_3/odometry:=/target_vessel_3/odometry",
            "-r /model/wamv/joint/left_engine_propeller_joint/cmd_thrust:=/wamv/thrusters/left/thrust",
            "-r /model/wamv/joint/right_engine_propeller_joint/cmd_thrust:=/wamv/thrusters/right/thrust",
            "-r /world/wamv_world/model/wamv/link/wamv/base_link/sensor/front_camera_sensor/image:=/wamv/sensors/camera/front/image",
            "-r /world/wamv_world/model/wamv/link/wamv/base_link/sensor/front_camera_sensor/camera_info:=/wamv/sensors/camera/front/camera_info",
            "-r /world/wamv_world/model/wamv/link/wamv/base_link/sensor/front_camera_sensor/depth_image:=/wamv/sensors/camera/front/depth",
            "-r /world/wamv_world/model/wamv/link/wamv/base_link/sensor/lidar_wamv_sensor/scan/points:=/wamv/sensors/front_lidar/points",
        ])
        self._spawn(
            f"{ros_setup} && ros2 run ros_gz_bridge parameter_bridge {bridge_args} --ros-args {remaps}",
            log_dir / 'bridge.log',
        )
        self._spawn(
            f"{ros_setup} && {ROOT}/venv/bin/python3 -m neupan_wamv.thrust_guard "
            f"--ros-args -p use_sim_time:=true -p command_timeout:=0.5 -p max_thrust:=250.0",
            log_dir / 'thrust_guard.log',
        )
        if self.enable_vision:
            self._spawn(
                f"{ros_setup} && {ROOT}/venv/bin/python3 -m neupan_wamv.vision_detector_node "
                f"--ros-args -p use_sim_time:=true -p detector:=hsv -p hsv_static_obstacles:=true "
                f"-p ranging:=depth_ipm -p process_rate:=10.0",
                log_dir / 'vision.log',
            )
        time.sleep(2.5)

    def stop(self):
        for p, f in reversed(self.procs):
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            except Exception:
                pass
        time.sleep(1.0)
        for p, f in reversed(self.procs):
            try:
                if p.poll() is None:
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            except Exception:
                pass
            try:
                f.close()
            except Exception:
                pass
        self.procs.clear()


class ClosedLoopRunnerNode(Node):
    """Runs one closed-loop episode against live Gazebo sensors and records trace."""

    def __init__(
        self,
        controller,
        scenario_id,
        z_min=0.15,
        z_max=2.50,
        enable_current=False,
        current_amp=0.25,
        enable_colregs=True,
        enable_time_align=True,
        enable_target_switch=True,
        target_delay_sec=0.0,
        wall_timeout_sec=360.0,
    ):
        super().__init__(
            'oe_benchmark_runner',
            parameter_overrides=[rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)],
        )
        self.controller = controller
        self.sc = SCENARIOS[scenario_id]
        self.scenario_id = scenario_id
        self.z_min = float(z_min)
        self.z_max = float(z_max)
        self.enable_current = bool(enable_current)
        self.current_amp = float(current_amp)
        self.enable_colregs = bool(enable_colregs)
        self.enable_time_align = bool(enable_time_align)
        self.enable_target_switch = bool(enable_target_switch)
        self.target_delay_sec = float(target_delay_sec)
        self.wall_timeout_sec = float(wall_timeout_sec)

        self.pose_history = PoseHistory(duration_ns=6_000_000_000)
        self.static_vision = StaticObstacleMemory(radius=20.0, max_points=2048, cell_size=0.25)
        self.vision_buffer = []
        self.pending_vision = deque(maxlen=20)
        self.pending_clouds = deque(maxlen=10)
        self._cloud_world = None
        self._cloud_stamp_ns = None
        self._last_lidar_stats = dict(raw=0, finite=0, rejected_low=0, rejected_high=0, kept=0)

        self.state = None
        self.full_pose = None
        self.last_odom_ns = None
        self.prev_state_for_sweep = None
        self.prev_targets_for_sweep = {}
        self.target_vessels = {}
        self.target_true_poses = {}
        self.delayed_target_queues = {t: deque() for t in self.sc['target_topics']}

        self.colregs = ColregsLayer(
            d_safe=14.0, t_horizon=20.0, keep_radius=4.5, act_range=40.0, always_give_way=True
        ) if (self.enable_colregs and self.sc['target_topics']) else None
        self._rule_bent = False
        self._rule_bent_target = None
        self._last_rule_bend_ns = None
        self._progress_anchor = None
        self._last_reroute_ns = None
        self._last_points_world = None

        self.wamv_verts = np.asarray(
            controller.planner.robot.vertices if hasattr(controller, 'planner')
            else controller.wamv.vertices if hasattr(controller, 'wamv')
            else controller.tracker.robot.vertices,
            dtype=float,
        )

        self.done = False
        self.done_reason = None
        self.start_sim_s = None
        self.start_wall_s = time.monotonic()
        self.records = []
        self.min_pier_clr = float('inf')
        self.min_buoy_clr = float('inf')
        self.min_vessel_clr = float('inf')
        self.collision = False
        self.arrived = False
        self.initialized_path = False

        sensor_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Odometry, '/wamv/ground_truth/odometry', self._odom_cb, 10)
        self.create_subscription(PointCloud2, '/wamv/sensors/front_lidar/points', self._cloud_cb, sensor_qos)
        self.create_subscription(PointCloud2, '/wamv/perception/vision_obstacles', self._vision_cb, sensor_qos)
        self.create_subscription(Vector3Stamped, '/wamv/thrusters/applied', self._applied_cb, 1)
        for topic in self.sc['target_topics']:
            self.create_subscription(Odometry, topic, lambda m, t=topic: self._target_cb(m, t), 10)

        self.cmd_pub = self.create_publisher(Vector3Stamped, '/wamv/thrusters/command', 1)
        self.curr_pub = self.create_publisher(Vector3, '/ocean_current', 1)
        self.timer = self.create_timer(0.1, self._tick)

    def _odom_cb(self, msg: Odometry):
        stamp_ns = stamp_to_ns(msg.header.stamp)
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        tw = msg.twist.twist
        quat = np.array([q.x, q.y, q.z, q.w], dtype=float)
        n = float(np.linalg.norm(quat))
        if n < 1e-12:
            return
        quat /= n
        roll, pitch, yaw = euler_from_quat(quat)
        self.pose_history.add(stamp_ns, [p.x, p.y, p.z], quat)
        self.state = np.array([[p.x], [p.y], [yaw], [tw.linear.x], [tw.linear.y], [tw.angular.z]], dtype=float)
        self.full_pose = (p.x, p.y, p.z, roll, pitch, yaw)
        self.last_odom_ns = stamp_ns
        if not self.initialized_path:
            wps = [np.array([[w[0]], [w[1]], [w[2]]]) for w in self.sc['waypoints']]
            self.controller.reset(self.state[:3], self.sc['goal'], waypoints=wps)
            self.initialized_path = True

    def _cloud_cb(self, msg: PointCloud2):
        self.pending_clouds.append(msg)

    def _vision_cb(self, msg: PointCloud2):
        self.pending_vision.append(msg)

    def _applied_cb(self, msg: Vector3Stamped):
        if hasattr(self.controller, 'set_applied_thrust'):
            self.controller.set_applied_thrust(msg.vector.x, msg.vector.y)

    def _target_cb(self, msg: Odometry, topic: str):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        quat = np.array([q.x, q.y, q.z, q.w], dtype=float)
        n = float(np.linalg.norm(quat))
        if n < 1e-12:
            return
        _, _, yaw = euler_from_quat(quat / n)
        self.target_true_poses[topic] = np.array([p.x, p.y, yaw], dtype=float)
        now_ns = self.get_clock().now().nanoseconds
        if self.target_delay_sec > 0.0:
            self.delayed_target_queues[topic].append((now_ns, msg))
            cutoff = now_ns - int(self.target_delay_sec * 1e9)
            while self.delayed_target_queues[topic] and self.delayed_target_queues[topic][0][0] <= cutoff:
                _, old_msg = self.delayed_target_queues[topic].popleft()
                v = target_from_odometry(old_msg, topic, self.target_vessels.get(topic), now_ns, 5.0, 'map')
                if v is not None:
                    self.target_vessels[topic] = v
        else:
            v = target_from_odometry(msg, topic, self.target_vessels.get(topic), now_ns, 3.0, 'map')
            if v is not None:
                self.target_vessels[topic] = v

    def _consume_lidar_and_vision(self, now_ns):
        t_p0 = time.perf_counter()
        # 3D LiDAR PointCloud2 clearance bandpass filter
        waiting = deque(maxlen=10)
        for msg in list(self.pending_clouds):
            st = stamp_to_ns(msg.header.stamp)
            age = (now_ns - st) * 1e-9
            if 0.0 <= age <= 0.6:
                pose = self.pose_history.lookup(st, 200_000_000)
                if pose is not None:
                    if self._cloud_stamp_ns is None or st > self._cloud_stamp_ns:
                        pts_raw = pc2.read_points_numpy(msg, field_names=('x', 'y', 'z'), skip_nans=False)
                        xy, stats = filter_3d_pointcloud_world(
                            pts_raw, pose, lidar_offset=(0.7, 0.0, 1.8),
                            z_min=self.z_min, z_max=self.z_max, range_max=55.0,
                            grid_cell=0.25, return_stats=True,
                        )
                        self._cloud_world = xy
                        self._cloud_stamp_ns = st
                        self._last_lidar_stats = stats
                else:
                    waiting.append(msg)
        self.pending_clouds = waiting

        # Vision cloud fusion
        v_wait = deque(maxlen=20)
        for msg in list(self.pending_vision):
            st = stamp_to_ns(msg.header.stamp)
            age = (now_ns - st) * 1e-9
            if age < 0 or age > 5.0:
                continue
            pose = self.pose_history.lookup(st, 200_000_000)
            if pose is None:
                if age < 0.5:
                    v_wait.append(msg)
                continue
            tagged = any(f.name == 'static_hint' for f in msg.fields)
            fields = ('x', 'y', 'z', 'static_hint') if tagged else ('x', 'y', 'z')
            pts = pc2.read_points_numpy(msg, field_names=fields, skip_nans=False)
            pts = pts[np.all(np.isfinite(pts[:, :3]), axis=1)]
            if len(pts):
                world = pose.rotation @ pts[:, :3].T.astype(np.float64) + pose.position[:, None]
                static = pts[:, 3] == 1.0 if tagged else np.zeros(len(pts), dtype=bool)
                center = self.state[:2, 0] if self.state is not None else pose.position[:2]
                self.static_vision.add(world[:2, static], center)
                if np.any(~static):
                    self.vision_buffer.append((st, world[:2, ~static]))
        self.pending_vision = v_wait
        self.vision_buffer = [(t, p) for t, p in self.vision_buffer if 0 <= (now_ns - t) * 1e-9 < 5.0]
        if self.state is not None:
            self.static_vision.prune(self.state[:2, 0])

        # Fuse LiDAR + Vision
        points = self._cloud_world
        static_mask = np.zeros(0 if points is None else points.shape[1], dtype=bool)
        stamps = np.full(len(static_mask), self._cloud_stamp_ns or 0, dtype=np.int64)
        batches = [p for _, p in self.vision_buffer]
        v_stamps = [np.full(p.shape[1], t, dtype=np.int64) for t, p in self.vision_buffer]
        v_static = [np.zeros(p.shape[1], dtype=bool) for _, p in self.vision_buffer]
        sp = self.static_vision.points()
        if sp is not None:
            batches.append(sp)
            v_stamps.append(np.full(sp.shape[1], self.last_odom_ns or 0, dtype=np.int64))
            v_static.append(np.ones(sp.shape[1], dtype=bool))
        if batches:
            vp = np.hstack(batches)
            points = vp if points is None else np.hstack([points, vp])
            static_mask = np.concatenate([static_mask] + v_static)
            stamps = np.concatenate([stamps] + v_stamps)

        radii = np.zeros(len(static_mask), dtype=float)
        radii[static_mask] = 2.0 * 0.30 + 0.05  # known buoy class radius + padding

        # Dynamic target alignment + association + COLREGs
        velocities = None
        groups = np.full(len(static_mask), -1, dtype=np.int64)
        give_way = False
        if self.sc['target_topics'] and self.target_vessels:
            epoch_ns = self.last_odom_ns
            timeout_s = 5.0 if self.target_delay_sec > 0 else 2.0
            max_extrap = 2.0 if self.enable_time_align else 0.0
            if self.enable_time_align:
                aligned = align_targets(self.target_vessels, epoch_ns, now_ns, timeout_s, max_extrap)
                points, velocities, groups = associate_points(
                    points, stamps, static_mask, self.target_vessels,
                    epoch_ns, now_ns, timeout_s, max_extrap, 4.0, self.state,
                )
            else:
                # Ablation: raw unaligned delayed positions (no extrapolation)
                aligned = {
                    name: TargetVessel(v.p[0, 0], v.p[1, 0], v.v[0, 0], v.v[1, 0], name)
                    for name, v in self.target_vessels.items()
                }
                velocities = np.zeros_like(points) if points is not None else None

            names = sorted(aligned)
            if names:
                bodies = [aligned[n] for n in names]
                groups = np.where(groups >= 0, groups + len(bodies), groups)
                bp = np.hstack([t.p for t in bodies])
                bv = np.hstack([t.v for t in bodies])
                bg = np.arange(len(bodies), dtype=np.int64)
                br = np.full(len(bodies), 2.155 + 0.05)
                points = bp if points is None else np.hstack((points, bp))
                velocities = bv if velocities is None else np.hstack((velocities, bv))
                groups = np.r_[groups, bg]
                radii = np.r_[radii, br]

                if self.colregs is not None:
                    cp_pts, cp_vel, infos, cp_names = self.colregs.virtual_points(
                        self.state, bodies, return_groups=True
                    )
                    give_way = any(role == 'give_way' for _, _, role in infos)
                    if cp_pts is not None:
                        gid = {n: i for i, n in enumerate(names)}
                        vg = np.array([gid[n] + len(names) for n in cp_names], dtype=np.int64)
                        points = np.hstack((points, cp_pts))
                        velocities = np.hstack((velocities, cp_vel))
                        groups = np.r_[groups, vg]
                        radii = np.r_[radii, np.zeros(cp_pts.shape[1])]

                    # Rule 14 detour + Target-ID switching
                    if hasattr(self.controller, 'planner'):
                        self._update_rule14_detour(aligned, infos, epoch_ns)
                        spd = 1.0 if give_way else self.controller.ref_speed
                        self.controller.planner.set_reference_speed(spd)

        t_perc_ms = (time.perf_counter() - t_p0) * 1000.0
        return points, velocities, radii, groups, give_way, t_perc_ms

    def _update_rule14_detour(self, aligned, infos, epoch_ns):
        candidates = {
            name: aligned[name]
            for name, sit, role in infos
            if sit == 'head_on' and role == 'give_way' and name in aligned
        }
        if not candidates:
            if self._rule_bent:
                self._rule_bent = False
                self._rule_bent_target = None
                cur_x = float(self.state[0, 0])
                downstream = [
                    np.array([[w[0]], [w[1]], [w[2]]], dtype=float)
                    for w in self.sc['waypoints'][1:]
                    if w[0] > cur_x + 2.0
                ]
                if not downstream:
                    downstream = [np.asarray(self.sc['goal'], dtype=float).reshape(3, 1)]
                self.controller.planner.update_initial_path_from_waypoints(
                    [self.state[:3].copy(), *downstream]
                )
                self.controller.planner.reset()
            return
        if not self.enable_target_switch and self._rule_bent:
            # Ablation: keep stale detour path even if target identity changed
            return
        own = self.state.reshape(-1)
        c, s = math.cos(own[2]), math.sin(own[2])
        own_v = np.array([[own[3] * c - own[4] * s], [own[3] * s + own[4] * c]])

        def risk(tgt):
            dcpa, tcpa = self.colregs.cpa(tgt.p - self.state[:2], tgt.v - own_v)
            return (tcpa if tcpa > 0 else math.inf, dcpa, float(np.linalg.norm(tgt.p - self.state[:2])), tgt.name)

        sel = min(candidates.values(), key=risk)
        cur = candidates.get(self._rule_bent_target)
        switch = (not self._rule_bent) or (cur is None)
        if cur is not None and sel.name != cur.name:
            nr, or_ = risk(sel), risk(cur)
            urgent = nr[0] <= 2.0 and nr[0] + 1.0 < or_[0]
            cooled = self._last_rule_bend_ns is None or (epoch_ns - self._last_rule_bend_ns) * 1e-9 >= 3.0
            better = or_[2] - nr[2] >= 2.0 or or_[0] - nr[0] >= 1.0
            switch = urgent or (cooled and better)
        if switch:
            x, y, psi = own[0], own[1], own[2]
            gx, gy = self.sc['goal'][0], self.sc['goal'][1]
            gd = max(1e-6, math.hypot(gx - x, gy - y))
            dx, dy = (gx - x) / gd, (gy - y) / gd
            px, py = dy, -dx
            off = 5.5
            lead = min(8.0, 0.4 * math.hypot(sel.p[0, 0] - x, sel.p[1, 0] - y))
            pass_x = min(float(sel.p[0, 0]), self.sc['bridge_x'] - 10.0)
            downstream = [
                np.array([[w[0]], [w[1]], [w[2]]], dtype=float)
                for w in self.sc['waypoints'][1:]
                if w[0] > pass_x + 2.0
            ]
            if not downstream:
                downstream = [np.asarray(self.sc['goal'], dtype=float).reshape(3, 1)]
            nxt = downstream[0]
            wps = [
                np.array([[x], [y], [psi]]),
                np.array([[x + dx * lead + px * off], [y + dy * lead + py * off], [psi]]),
                np.array([[pass_x + px * off], [sel.p[1, 0] + py * off],
                          [math.atan2(float(nxt[1, 0]) - (sel.p[1, 0] + py * off),
                                      float(nxt[0, 0]) - (pass_x + px * off))]]),
                *downstream,
            ]
            self.controller.planner.update_initial_path_from_waypoints(wps)
            self.controller.planner.reset()
            self._rule_bent = True
            self._rule_bent_target = sel.name
            self._last_rule_bend_ns = int(epoch_ns)

    def _check_stall_and_reroute(self, now_ns, give_way):
        """Mirror neupan_node.py check_stall_and_reroute() to escape dead-ahead local minima."""
        if not hasattr(self.controller, 'planner') or self._rule_bent or give_way:
            return
        x, y, psi = float(self.state[0, 0]), float(self.state[1, 0]), float(self.state[2, 0])
        gx, gy = float(self.sc['goal'][0]), float(self.sc['goal'][1])
        goal_dist = math.hypot(gx - x, gy - y)
        if self._progress_anchor is None:
            self._progress_anchor = (goal_dist, now_ns)
            return
        adist, at_ns = self._progress_anchor
        if goal_dist < adist - 0.4:
            self._progress_anchor = (goal_dist, now_ns)
            return
        if goal_dist < 4.0:
            self._progress_anchor = (goal_dist, now_ns)
            return
        if (now_ns - at_ns) * 1e-9 < 2.0:
            return
        if self._last_reroute_ns is not None and (now_ns - self._last_reroute_ns) * 1e-9 < 6.0:
            return
        pts = self._last_points_world
        if pts is None or pts.shape[1] == 0:
            self._progress_anchor = (goal_dist, now_ns)
            return
        c, s = math.cos(psi), math.sin(psi)
        rel = np.array([[c, s], [-s, c]]) @ (pts - np.array([[x], [y]]))
        ahead = (rel[0] > 0.5) & (rel[0] < 12.0) & (np.abs(rel[1]) < 2.5)
        if not np.any(ahead):
            self._progress_anchor = (goal_dist, now_ns)
            return
        corridor = rel[:, ahead]
        blocker = corridor[:, np.argmin(corridor[0])]
        left = corridor[1][corridor[1] > 0]
        right = corridor[1][corridor[1] < 0]
        left_clear = float(left.min()) if left.size else math.inf
        right_clear = float(-right.max()) if right.size else math.inf
        side = 1.0 if left_clear >= right_clear else -1.0
        wx = x + c * float(blocker[0]) - s * float(blocker[1])
        wy = y + s * float(blocker[0]) + c * float(blocker[1])
        dirx, diry = (gx - x) / max(goal_dist, 1e-6), (gy - y) / max(goal_dist, 1e-6)
        esc = np.array([wx, wy]) + side * 3.2 * np.array([-diry, dirx])
        # Preserve downstream scenario bridge-entry waypoints ahead of the escape point
        downstream = [
            np.array([[w[0]], [w[1]], [w[2]]], dtype=float)
            for w in self.sc['waypoints'][1:]
            if w[0] > esc[0] + 2.0
        ]
        if not downstream:
            downstream = [np.asarray(self.sc['goal'], dtype=float).reshape(3, 1)]
        next_wp = downstream[0]
        esc_yaw = math.atan2(float(next_wp[1, 0]) - esc[1], float(next_wp[0, 0]) - esc[0])
        wps = [
            np.array([[x], [y], [psi]], dtype=float),
            np.array([[esc[0]], [esc[1]], [esc_yaw]], dtype=float),
            *downstream,
        ]
        self.controller.planner.update_initial_path_from_waypoints(wps)
        self.controller.planner.reset()
        self._last_reroute_ns = now_ns
        self._progress_anchor = (goal_dist, now_ns)
        print(f"[ANTI-STALL] {self.scenario_id} rerouted via ({esc[0]:.1f}, {esc[1]:.1f}) side={'L' if side > 0 else 'R'}")

    def _compute_true_clearances(self):
        cur_pose = self.state[:3, 0].copy()
        prev_pose = cur_pose if self.prev_state_for_sweep is None else self.prev_state_for_sweep
        # Piers
        pier_c = min(
            swept_polygon_clearance(prev_pose, cur_pose, self.wamv_verts, np.zeros(3), np.zeros(3), poly)
            for poly in self.sc['piers']
        ) if self.sc['piers'] else float('inf')
        # Buoys
        buoy_c = float('inf')
        for bx, by, br in self.sc['buoys']:
            c = swept_hull_clearance(prev_pose, cur_pose, np.array([[bx], [by]]), self.wamv_verts) - br
            buoy_c = min(buoy_c, c)
        # Dynamic vessels
        vessel_c = float('inf')
        for tname, tpose in self.target_true_poses.items():
            tprev = self.prev_targets_for_sweep.get(tname, tpose)
            c = swept_polygon_clearance(prev_pose, cur_pose, self.wamv_verts, tprev, tpose, TARGET_HULL_VERTS)
            vessel_c = min(vessel_c, c)
            self.prev_targets_for_sweep[tname] = tpose.copy()
        self.prev_state_for_sweep = cur_pose.copy()
        return float(pier_c), float(buoy_c), float(vessel_c)

    def _publish_cmd(self, left, right, now_msg):
        msg = Vector3Stamped()
        msg.header.stamp = now_msg
        msg.vector.x = float(left)
        msg.vector.y = float(right)
        self.cmd_pub.publish(msg)

    def _tick(self):
        if self.done:
            return
        if time.monotonic() - self.start_wall_s > self.wall_timeout_sec:
            self.done = True
            self.done_reason = 'wall_timeout'
            return
        if self.state is None or not self.initialized_path:
            return

        now = self.get_clock().now()
        now_ns = now.nanoseconds
        sim_s = now_ns * 1e-9
        if self.start_sim_s is None:
            self.start_sim_s = sim_s
        elapsed = sim_s - self.start_sim_s

        # Publish spatially/temporally varying bridge cross-current
        if self.enable_current:
            bx = self.sc['bridge_x']
            env_fac = math.exp(-((float(self.state[0, 0]) - bx) ** 2) / (2.0 * 6.0 ** 2))
            vy_curr = self.current_amp * env_fac * (1.0 + 0.35 * math.sin(2.0 * math.pi * 0.25 * elapsed))
            vx_curr = -0.10 * env_fac
            self.curr_pub.publish(Vector3(x=float(vx_curr), y=float(vy_curr), z=0.0))

        points, vels, radii, groups, give_way, t_perc_ms = self._consume_lidar_and_vision(now_ns)
        self._last_points_world = points
        self._check_stall_and_reroute(now_ns, give_way)
        tl, tr, info = self.controller.step(
            self.state, points, vels, radii, groups, give_way=give_way
        )
        self._publish_cmd(tl, tr, now.to_msg())

        pier_c, buoy_c, vessel_c = self._compute_true_clearances()
        self.min_pier_clr = min(self.min_pier_clr, pier_c)
        self.min_buoy_clr = min(self.min_buoy_clr, buoy_c)
        self.min_vessel_clr = min(self.min_vessel_clr, vessel_c)
        min_all = min(pier_c, buoy_c, vessel_c)
        if min_all < 0.0:
            self.collision = True

        x, y, z, roll, pitch, yaw = self.full_pose
        self.records.append({
            't': round(elapsed, 3),
            'x': round(x, 4), 'y': round(y, 4), 'z': round(z, 4),
            'roll_deg': round(math.degrees(roll), 3),
            'pitch_deg': round(math.degrees(pitch), 3),
            'yaw': round(yaw, 4),
            'u': round(float(self.state[3, 0]), 4),
            'v': round(float(self.state[4, 0]), 4),
            'r': round(float(self.state[5, 0]), 4),
            'tl': round(tl, 2), 'tr': round(tr, 2),
            'pier_clr': round(pier_c, 4) if math.isfinite(pier_c) else None,
            'buoy_clr': round(buoy_c, 4) if math.isfinite(buoy_c) else None,
            'vessel_clr': round(vessel_c, 4) if math.isfinite(vessel_c) else None,
            't_perc_ms': round(t_perc_ms, 3),
            't_ctrl_ms': round(float(info.get('t_total_ms', 0.0)), 3),
            'lidar_rej_high': int(self._last_lidar_stats.get('rejected_high', 0)),
            'lidar_rej_low': int(self._last_lidar_stats.get('rejected_low', 0)),
            'lidar_kept': int(self._last_lidar_stats.get('kept', 0)),
        })

        dist_goal = math.hypot(self.sc['goal'][0] - x, self.sc['goal'][1] - y)
        if dist_goal < 2.0 and math.hypot(float(self.state[3, 0]), float(self.state[4, 0])) < 0.35:
            self.arrived = True
            self.done = True
            self.done_reason = 'arrived'
            self._publish_cmd(0.0, 0.0, now.to_msg())
        elif elapsed >= self.sc['max_sim_time']:
            self.done = True
            self.done_reason = 'sim_timeout'
            self._publish_cmd(0.0, 0.0, now.to_msg())


def run_gazebo_episode(
    scenario_id,
    controller_factory,
    out_json_path,
    log_dir,
    **runner_kwargs,
):
    """Run one complete isolated Gazebo episode with atomic checkpoint saving."""
    out_path = Path(out_json_path)
    if out_path.exists():
        print(f"[CKPT SKIP] {out_path.name} already exists")
        return json.loads(out_path.read_text())

    sc = SCENARIOS[scenario_id]
    stack = GazeboStack(sc['world'], enable_vision=True)
    stack.start(log_dir)
    try:
        rclpy.init()
        ctrl = controller_factory()
        node = ClosedLoopRunnerNode(ctrl, scenario_id, **runner_kwargs)
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.05)

        recs = node.records
        tl_arr = np.array([r['tl'] for r in recs]) if recs else np.zeros(1)
        tr_arr = np.array([r['tr'] for r in recs]) if recs else np.zeros(1)
        dt_smooth = float(np.mean(0.5 * (np.abs(np.diff(tl_arr)) + np.abs(np.diff(tr_arr))))) if len(recs) > 1 else 0.0
        # Metrics inside bridge span window X in [bx-5, bx+5]
        bx = sc['bridge_x']
        span_recs = [r for r in recs if abs(r['x'] - bx) <= 5.0]
        max_sway_span = max((abs(r['v']) for r in span_recs), default=max((abs(r['v']) for r in recs), default=0.0))
        yaw_err_span = [abs(r['yaw']) for r in span_recs]
        yaw_rmse_deg = float(math.degrees(math.sqrt(np.mean(np.square(yaw_err_span))))) if yaw_err_span else 0.0

        summary = {
            'scenario': scenario_id,
            'controller': getattr(ctrl, 'name', type(ctrl).__name__),
            'runner_kwargs': {k: v for k, v in runner_kwargs.items() if isinstance(v, (int, float, bool, str))},
            'done_reason': node.done_reason,
            'arrived': bool(node.arrived),
            'collision': bool(node.collision),
            'success': bool(node.arrived and not node.collision),
            'steps': len(recs),
            'sim_duration_s': recs[-1]['t'] if recs else 0.0,
            'min_pier_clearance_m': node.min_pier_clr if math.isfinite(node.min_pier_clr) else None,
            'min_buoy_clearance_m': node.min_buoy_clr if math.isfinite(node.min_buoy_clr) else None,
            'min_vessel_clearance_m': node.min_vessel_clr if math.isfinite(node.min_vessel_clr) else None,
            'min_overall_clearance_m': min(
                x for x in (node.min_pier_clr, node.min_buoy_clr, node.min_vessel_clr, 999.0) if math.isfinite(x)
            ),
            'max_sway_in_span_mps': round(float(max_sway_span), 4),
            'yaw_rmse_in_span_deg': round(yaw_rmse_deg, 3),
            'thrust_smoothness_n_per_step': round(dt_smooth, 3),
            'mean_perc_ms': round(float(np.mean([r['t_perc_ms'] for r in recs])), 3) if recs else 0.0,
            'mean_ctrl_ms': round(float(np.mean([r['t_ctrl_ms'] for r in recs])), 3) if recs else 0.0,
            'mean_total_ms': round(float(np.mean([r['t_perc_ms'] + r['t_ctrl_ms'] for r in recs])), 3) if recs else 0.0,
            'p95_total_ms': round(float(np.quantile([r['t_perc_ms'] + r['t_ctrl_ms'] for r in recs], 0.95)), 3) if recs else 0.0,
            'total_lidar_rejected_high': int(sum(r['lidar_rej_high'] for r in recs)),
            'max_pitch_deg': round(max((abs(r['pitch_deg']) for r in recs), default=0.0), 3),
            'trace': recs,
        }
        node.destroy_node()
        rclpy.shutdown()
    finally:
        stack.stop()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(summary, indent=2))
    os.replace(tmp, out_path)
    print(
        f"[CKPT SAVED] {out_path.name}: success={summary['success']} arrived={summary['arrived']} "
        f"collision={summary['collision']} min_clr={summary['min_overall_clearance_m']:.3f}m "
        f"total_ms={summary['mean_total_ms']:.1f}"
    )
    return summary
