"""
NeuPAN 3-DOF MPC bridge node for the WAM-V USV in Gazebo.

Subscribes:
    /wamv/ground_truth/odometry  (nav_msgs/Odometry)   -- full 6-dim state
    /wamv/sensors/front_lidar/scan (sensor_msgs/LaserScan) -- obstacle points
    /goal_pose                   (geometry_msgs/PoseStamped) -- RViz 2D Goal Pose

Publishes:
    /wamv/thrusters/command (geometry_msgs/Vector3Stamped) -- guarded left/right N
    /neupan/initial_path         (nav_msgs/Path)
    /neupan/ref_trajectory       (nav_msgs/Path)
    /neupan/opt_trajectory       (nav_msgs/Path)
    /neupan/markers              (visualization_msgs/MarkerArray)
    TF: map -> wamv/base_link
"""

import math
import time
from collections import deque

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

from sensor_msgs.msg import LaserScan, PointCloud2, PointField
from sensor_msgs_py import point_cloud2 as pc2
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped, TransformStamped, Point, Vector3Stamped
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import TransformBroadcaster

from neupan import neupan
from neupan_wamv.pose_history import PoseHistory, stamp_to_ns
from neupan_wamv.lifecycle import run_stoppable_node
from neupan_wamv.obstacle_memory import StaticObstacleMemory
from neupan_wamv.lidar_filter import filter_3d_pointcloud_world


def yaw_from_quaternion(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def quaternion_from_yaw(yaw):
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


class NeupanWamvNode(Node):

    def __init__(self):
        super().__init__('neupan_wamv')

        # ---------------- parameters ----------------
        self.declare_parameter('planner_config', '')
        self.declare_parameter('odom_topic', '/wamv/ground_truth/odometry')
        self.declare_parameter('scan_topic', '/wamv/sensors/front_lidar/scan')
        self.declare_parameter('thrust_command_topic', '/wamv/thrusters/command')
        self.declare_parameter('applied_thrust_topic', '/wamv/thrusters/applied')
        self.declare_parameter('odom_timeout', 0.5)
        self.declare_parameter('odom_wall_timeout', 1.0)
        self.declare_parameter('scan_timeout', 0.5)
        self.declare_parameter('require_scan', True)
        self.declare_parameter('pose_max_gap', 0.2)
        self.declare_parameter('scan_height', 1.8)
        self.declare_parameter('goal_topic', '/goal_pose')
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('base_frame', 'wamv/base_link')
        self.declare_parameter('scan_offset', [0.7, 0.0, 0.0])  # lidar pose in base frame
        self.declare_parameter('scan_angle_min', -3.14)
        self.declare_parameter('scan_angle_max', 3.14)
        self.declare_parameter('scan_downsample', 6)
        self.declare_parameter('scan_range_max', 100.0)  # additional range clipping
        # 3D LiDAR world-height clearance bandpass filter (bridge mode)
        self.declare_parameter('use_3d_lidar', False)
        self.declare_parameter('points_topic', '/wamv/sensors/front_lidar/points')
        self.declare_parameter('lidar_clearance_z_min', 0.15)
        self.declare_parameter('lidar_clearance_z_max', 2.50)
        self.declare_parameter('lidar_grid_cell', 0.25)
        self.declare_parameter('require_goal', True)     # wait for /goal_pose before moving
        # active braking on arrival: T = -gain * u (N per thruster), |T| <= brake_max,
        # disabled below u_min to avoid dithering against wave drift
        self.declare_parameter('arrive_brake_gain', 100.0)
        self.declare_parameter('arrive_brake_max', 250.0)
        self.declare_parameter('arrive_brake_u_min', 0.1)
        self.declare_parameter('terminal_approach_radius', 6.0)
        self.declare_parameter('terminal_pose_gain', 4.0)
        self.declare_parameter('terminal_speed_gain', 2.0)
        self.declare_parameter('publish_tf', True)
        # vision fusion: append camera IPM obstacle points to the lidar cloud
        self.declare_parameter('enable_vision_fusion', True)
        self.declare_parameter('require_vision', False)
        self.declare_parameter('vision_timeout', 1.0)
        self.declare_parameter('vision_wall_timeout', 2.0)
        self.declare_parameter('vision_loss_action', 'stop')
        self.declare_parameter('vision_loss_slow_speed', 0.6)
        self.declare_parameter('vision_topic', '/wamv/perception/vision_obstacles')
        # Unclassified/moving observations expire by time. Explicitly static
        # buoys use a bounded local map so a blind turn cannot erase them.
        self.declare_parameter('vision_memory', 5.0)
        self.declare_parameter('vision_static_radius', 20.0)
        self.declare_parameter('vision_static_max_points', 2048)
        self.declare_parameter('vision_static_cell_size', 0.25)
        self.declare_parameter('vision_static_object_radius', 0.0)
        self.declare_parameter('vision_static_position_padding', 0.0)
        # COLREGs: inject rule-shaped virtual obstacle points for target vessels
        self.declare_parameter('enable_colregs', True)
        self.declare_parameter('target_odom_topics', [''])  # ground-truth odom of target vessels
        self.declare_parameter('colregs_always_give_way', True)  # cautious USV: always avoid
        self.declare_parameter('colregs_d_safe', 14.0)
        self.declare_parameter('colregs_t_horizon', 20.0)
        # Virtual ring radius; validate standoff against actual target geometry.
        self.declare_parameter('colregs_keep_radius', 6.0)
        # only classify/act on an encounter within this range: firing the rule
        # from far out makes an over-early detour that swings back across the
        # target's track (a second, closer encounter)
        self.declare_parameter('colregs_act_range', 40.0)
        # Rule 8(e): slacken speed in a give-way encounter so the maneuver has
        # time to develop -- at full speed + target speed the own ship gets
        # squeezed into a panicked reverse/spin while the target runs it down
        self.declare_parameter('colregs_slow_speed', 1.0)
        # lateral offset of the reference-path detour inserted for a head-on
        # give-way encounter (bend the reference to starboard, Rule 14)
        self.declare_parameter('rule_detour_offset', 7.0)
        # dynamic association: sensor points near a tracked target inherit its
        # velocity, so the planner extrapolates the real echo of a moving
        # vessel instead of treating it as a static point frozen in place
        self.declare_parameter('target_assoc_radius', 4.0)  # m, gating radius
        self.declare_parameter('target_timeout', 2.0)       # s, drop dead tracks
        self.declare_parameter('target_max_extrapolation', 2.0)
        # Radius about the target odometry origin enclosing its physical hull.
        # Zero keeps unknown target geometry in the legacy observed-point mode.
        self.declare_parameter('target_footprint_radius', 0.0)
        self.declare_parameter('target_footprint_padding', 0.0)
        self.declare_parameter('rule_switch_margin', 2.0)
        self.declare_parameter('rule_switch_cooldown', 3.0)
        self.declare_parameter('rule_switch_urgent_tcpa', 2.0)
        # anti-stall: an obstacle dead ahead can balance the tracking and
        # avoidance gradients so the boat oscillates fore/aft forever (local
        # minimum of the local planner). Detect no-progress and bend the
        # reference path around the blocker with a lateral waypoint.
        self.declare_parameter('stall_time', 2.0)      # s without progress -> stalled
        self.declare_parameter('stall_move', 0.4)      # m, below this counts as no progress
        self.declare_parameter('stall_goal_dist', 4.0) # m, only re-route beyond this
        self.declare_parameter('reroute_offset', 4.0)  # m, lateral shift of escape waypoint
        self.declare_parameter('reroute_cooldown', 6.0)  # s between re-routes

        config = self.get_parameter('planner_config').value
        if not config:
            raise RuntimeError('planner_config parameter is required')

        self.map_frame = self.get_parameter('map_frame').value
        self.base_frame = self.get_parameter('base_frame').value
        self.scan_offset = list(self.get_parameter('scan_offset').value)
        self.scan_angle_range = [
            self.get_parameter('scan_angle_min').value,
            self.get_parameter('scan_angle_max').value,
        ]
        self.scan_downsample = int(self.get_parameter('scan_downsample').value)
        self.scan_range_max = self.get_parameter('scan_range_max').value
        self.require_goal = self.get_parameter('require_goal').value
        self.arrive_brake_gain = self.get_parameter('arrive_brake_gain').value
        self.arrive_brake_max = self.get_parameter('arrive_brake_max').value
        self.arrive_brake_u_min = self.get_parameter('arrive_brake_u_min').value
        self.publish_tf = self.get_parameter('publish_tf').value
        self.odom_timeout = float(self.get_parameter('odom_timeout').value)
        self.odom_wall_timeout = float(self.get_parameter('odom_wall_timeout').value)
        self.scan_timeout = float(self.get_parameter('scan_timeout').value)
        self.require_scan = self.get_parameter('require_scan').value
        self.pose_max_gap_ns = int(self.get_parameter('pose_max_gap').value * 1e9)
        self.scan_height = float(self.get_parameter('scan_height').value)
        self.use_3d_lidar = bool(self.get_parameter('use_3d_lidar').value)
        self.lidar_clearance_z_min = float(self.get_parameter('lidar_clearance_z_min').value)
        self.lidar_clearance_z_max = float(self.get_parameter('lidar_clearance_z_max').value)
        self.lidar_grid_cell = float(self.get_parameter('lidar_grid_cell').value)
        self.pending_pointclouds = deque(maxlen=10)
        self._last_lidar_filter_stats = None
        if min(self.odom_timeout, self.odom_wall_timeout, self.scan_timeout) <= 0:
            raise ValueError('sensor timeouts must be positive')

        # ---------------- planner ----------------
        self.planner = neupan.init_from_yaml(config)
        self.terminal_approach_radius = float(self.get_parameter('terminal_approach_radius').value)
        self.terminal_pose_gain = float(self.get_parameter('terminal_pose_gain').value)
        self.terminal_speed_gain = float(self.get_parameter('terminal_speed_gain').value)
        terminal_parameters = (self.terminal_approach_radius,
                               self.terminal_pose_gain, self.terminal_speed_gain)
        if (not all(math.isfinite(v) for v in terminal_parameters)
                or self.terminal_approach_radius < 0
                or min(self.terminal_pose_gain, self.terminal_speed_gain) <= 0):
            raise ValueError('terminal radius must be nonnegative and gains positive and finite')
        self._cruise_q_s = self.planner.adjust_parameters[0].detach().clone()
        self._cruise_p_u = self.planner.adjust_parameters[1].detach().clone()
        self._terminal_active = False
        self.get_logger().info(
            f'NeuPAN 3-DOF planner loaded: kinematics={self.planner.robot.kinematics}, '
            f'T={self.planner.T}, dt={self.planner.dt}'
        )

        self.state = None       # (6, 1): x, y, psi, u, v, r
        self.scan_msg = None
        self.pending_scans = deque(maxlen=10)
        self._scan_stamp_ns = None
        self._scan_world = None
        self.pose_history = PoseHistory(duration_ns=6_000_000_000)
        self.pending_vision = deque(maxlen=20)
        self._sensor_stopped = False
        self._last_thrust = np.zeros(2)
        self._last_thrust_ns = None
        self._last_applied_stamp_ns = None
        self.goal_received = not self.require_goal

        self.enable_vision_fusion = self.get_parameter('enable_vision_fusion').value
        self.require_vision = bool(self.get_parameter('require_vision').value)
        self.vision_timeout = float(self.get_parameter('vision_timeout').value)
        self.vision_wall_timeout = float(self.get_parameter('vision_wall_timeout').value)
        self.vision_loss_action = str(self.get_parameter('vision_loss_action').value)
        self.vision_loss_slow_speed = float(self.get_parameter('vision_loss_slow_speed').value)
        if (not all(math.isfinite(x) and x > 0 for x in
                (self.vision_timeout, self.vision_wall_timeout, self.vision_loss_slow_speed))
                or self.vision_loss_action not in ('stop', 'slow')
                or (self.require_vision and not self.enable_vision_fusion)):
            raise ValueError('invalid required-vision timeouts, action, or fusion setting')
        self._vision_stamp_ns = self._vision_wall = None
        self.vision_memory = self.get_parameter('vision_memory').value
        # TTL memory contains only dynamic or unclassified observations.
        self.vision_memory_buffer = []
        self.static_vision_memory = StaticObstacleMemory(
            radius=self.get_parameter('vision_static_radius').value,
            max_points=self.get_parameter('vision_static_max_points').value,
            cell_size=self.get_parameter('vision_static_cell_size').value)
        self._vision_static_mask = np.zeros(0, dtype=bool)
        self.vision_static_object_radius = float(self.get_parameter('vision_static_object_radius').value)
        self.vision_static_position_padding = float(self.get_parameter('vision_static_position_padding').value)
        if not all(math.isfinite(x) and x >= 0 for x in
                (self.vision_static_object_radius, self.vision_static_position_padding)):
            raise ValueError('static object radius and position padding must be nonnegative')

        self.last_odom_sec = None  # to detect Gazebo world reset (sim time jump back)
        self.last_odom_wall = None

        # COLREGs layer + target vessel tracking
        self.enable_colregs = self.get_parameter('enable_colregs').value
        self.target_assoc_radius = self.get_parameter('target_assoc_radius').value
        self.target_timeout = self.get_parameter('target_timeout').value
        self.target_max_extrapolation = float(self.get_parameter('target_max_extrapolation').value)
        self.target_footprint_radius = float(self.get_parameter('target_footprint_radius').value)
        self.target_footprint_padding = float(self.get_parameter('target_footprint_padding').value)
        if not all(math.isfinite(value) and value >= 0 for value in
                   (self.target_footprint_radius, self.target_footprint_padding)):
            raise ValueError('target footprint radius and padding must be finite and nonnegative')
        self.rule_switch_margin = float(self.get_parameter('rule_switch_margin').value)
        self.rule_switch_cooldown = float(self.get_parameter('rule_switch_cooldown').value)
        self.rule_switch_urgent_tcpa = float(self.get_parameter('rule_switch_urgent_tcpa').value)
        if (not all(math.isfinite(x) and x > 0 for x in
                (self.target_timeout, self.target_max_extrapolation, self.target_assoc_radius,
                 self.rule_switch_margin, self.rule_switch_cooldown, self.rule_switch_urgent_tcpa))):
            raise ValueError('target timing, association and switch parameters must be positive')
        self.colregs = None
        self.target_vessels = {}  # topic -> TargetVessel (world frame)
        if self.enable_colregs:
            from neupan_wamv.colregs import ColregsLayer
            self.colregs = ColregsLayer(
                d_safe=self.get_parameter('colregs_d_safe').value,
                t_horizon=self.get_parameter('colregs_t_horizon').value,
                keep_radius=self.get_parameter('colregs_keep_radius').value,
                act_range=self.get_parameter('colregs_act_range').value,
                always_give_way=self.get_parameter('colregs_always_give_way').value)
        self.colregs_slow_speed = self.get_parameter('colregs_slow_speed').value
        self.planner_ref_speed = self.planner.ref_speed  # cruise speed from yaml
        self._current_ref_speed = self.planner.ref_speed
        self._colregs_infos = []  # (name, situation, role) from the last cycle
        self.rule_detour_offset = self.get_parameter('rule_detour_offset').value
        self._rule_bent = False    # True while the reference is bent for a rule maneuver
        self._rule_bent_target = self._last_rule_bend_ns = None

        # anti-stall re-route state
        self.stall_time = self.get_parameter('stall_time').value
        self.stall_move = self.get_parameter('stall_move').value
        self.stall_goal_dist = self.get_parameter('stall_goal_dist').value
        self.reroute_offset = self.get_parameter('reroute_offset').value
        self.reroute_cooldown = self.get_parameter('reroute_cooldown').value
        self.goal = None               # (3, 1) current goal, kept for re-routing
        self._progress_anchor = None   # (x, y, stamp) of last confirmed progress
        self._last_reroute = None      # stamp of the last re-route
        self._last_points_world = None  # latest fused obstacle points (world frame)
        # station-keeping before the first goal: without it the unpowered boat
        # drifts with the waves (and can end up on the coast while the
        # operator is still setting things up)
        self._need_anchor = True
        self._anchor_active = False      # True while holding at the auto anchor
        self._last_anchor_refresh = None

        # ---------------- ROS interfaces ----------------
        sensor_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)

        self.create_subscription(
            Odometry, self.get_parameter('odom_topic').value, self.odom_callback, 10)
        self.create_subscription(
            LaserScan, self.get_parameter('scan_topic').value, self.scan_callback, sensor_qos)
        if self.use_3d_lidar:
            self.create_subscription(
                PointCloud2, self.get_parameter('points_topic').value,
                self.points_callback, sensor_qos)
        self.create_subscription(
            PoseStamped, self.get_parameter('goal_topic').value, self.goal_callback, 10)
        if self.enable_vision_fusion:
            self.create_subscription(
                PointCloud2, self.get_parameter('vision_topic').value,
                self.vision_callback, sensor_qos)
        if self.enable_colregs or self.target_footprint_radius > 0:
            from neupan_wamv.colregs import TargetVessel
            self._TargetVessel = TargetVessel
            for topic in self.get_parameter('target_odom_topics').value:
                if topic:
                    self.create_subscription(
                        Odometry, topic,
                        lambda m, t=topic: self.target_odom_callback(m, t), 10)

        self.command_pub = self.create_publisher(
            Vector3Stamped, self.get_parameter('thrust_command_topic').value, 1)
        self.create_subscription(
            Vector3Stamped, self.get_parameter('applied_thrust_topic').value,
            self.applied_thrust_callback, 1)

        self.initial_path_pub = self.create_publisher(Path, '/neupan/initial_path', 1)
        self.ref_path_pub = self.create_publisher(Path, '/neupan/ref_trajectory', 1)
        self.opt_path_pub = self.create_publisher(Path, '/neupan/opt_trajectory', 1)
        self.marker_pub = self.create_publisher(MarkerArray, '/neupan/markers', 1)

        self.tf_broadcaster = TransformBroadcaster(self)

        self.timer = self.create_timer(self.planner.dt, self.control_loop)
        self.get_logger().info('waiting for odometry'
                               + (' and goal pose (RViz "2D Goal Pose")' if self.require_goal else ''))

    # ---------------- callbacks ----------------

    def odom_callback(self, msg: Odometry):
        # A rejected sample must not renew the valid-state lease or reset the
        # world. The bridge contract is a map pose and a base-frame twist.
        stamp_ns = stamp_to_ns(msg.header.stamp)
        now_ns = self.get_clock().now().nanoseconds
        age = (now_ns - stamp_ns) * 1e-9
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        tw = msg.twist.twist
        values = np.array([p.x, p.y, p.z, q.x, q.y, q.z, q.w,
                           tw.linear.x, tw.linear.y, tw.linear.z,
                           tw.angular.x, tw.angular.y, tw.angular.z], dtype=float)
        norm = np.linalg.norm(values[3:7])
        if (msg.header.frame_id != self.map_frame or msg.child_frame_id != self.base_frame
                or not 0 <= msg.header.stamp.nanosec < 1_000_000_000
                or stamp_ns < 0 or not 0 <= age <= self.odom_timeout
                or not np.isfinite(values).all() or not math.isfinite(norm) or norm < 1e-12):
            self.get_logger().warn('invalid or stale odometry; dropping', throttle_duration_sec=2.)
            return
        quaternion = values[3:7] / norm
        qx, qy, qz, qw = quaternion
        yaw = math.atan2(2*(qw*qz + qx*qy), 1 - 2*(qy*qy + qz*qz))
        # detect a Gazebo world reset (sim time jumps backwards) and drop the
        # stale goal, otherwise the boat immediately races back to the old goal;
        # when the clock has not moved backwards, drop late/duplicate samples.
        stamp = stamp_ns * 1e-9
        last_ns = None if self.last_odom_sec is None else int(round(self.last_odom_sec * 1e9))
        if last_ns is not None:
            if now_ns < last_ns - 1_000:
                self.on_world_reset()
            elif stamp_ns <= last_ns:
                self.get_logger().warn('late or duplicate odometry; dropping', throttle_duration_sec=2.)
                return
        self.last_odom_sec = stamp
        self.last_odom_wall = time.monotonic()

        self.pose_history.add(stamp_ns, values[:3], quaternion)
        self.state = np.array(
            [[p.x], [p.y], [yaw], [tw.linear.x], [tw.linear.y], [tw.angular.z]])

        # hold position at the spawn point until the operator gives a goal
        if self.require_goal and not self.goal_received and self._need_anchor:
            self._need_anchor = False
            anchor = self.state[0:3].copy()
            anchor[0, 0] += 0.5 * math.cos(yaw)  # non-degenerate path: 0.5 m ahead
            anchor[1, 0] += 0.5 * math.sin(yaw)
            self._set_goal(anchor)
            self._anchor_active = True
            self.get_logger().info(
                f'station-keeping at ({anchor[0,0]:.1f}, {anchor[1,0]:.1f}), '
                'waiting for a goal pose')

        if self.publish_tf:
            # TF and fusion must use the same normalized orientation. Keep the
            # received message unchanged for other consumers.
            from copy import deepcopy
            normalized = deepcopy(msg)
            orientation = normalized.pose.pose.orientation
            orientation.x, orientation.y, orientation.z, orientation.w = map(float, quaternion)
            self.broadcast_tf(normalized)

    def _set_goal(self, goal):
        """New (3, 1) goal: rebuild the reference path and re-arm everything."""
        start = self.state[0:3].copy()
        self.planner.update_initial_path_from_goal(start, goal)
        self.planner.reset()
        self.goal_received = True
        self.goal = goal
        self._progress_anchor = None  # fresh path: re-arm the stall detector
        self.publish_initial_path()

    def on_world_reset(self):
        """Clear the goal and stop the boat after a Gazebo world reset."""
        self.get_logger().warn('world reset detected: clearing goal, stopping the boat')
        self.goal_received = not self.require_goal
        self.goal = None
        self.update_terminal_weights(give_way=False)
        self._progress_anchor = None
        self._last_reroute = None
        self._last_anchor_refresh = None
        self._last_points_world = None
        self._rule_bent = False
        self._rule_bent_target = self._last_rule_bend_ns = None
        self._colregs_infos = []
        self._colregs_points = None
        if self.colregs is not None:
            self.colregs.reset()
        self.planner.set_reference_speed(self.planner_ref_speed)
        self._current_ref_speed = self.planner_ref_speed
        self._anchor_active = False
        self._need_anchor = True  # re-anchor at the reset pose
        self.planner.reset()
        self.vision_memory_buffer.clear()
        self.static_vision_memory.clear()
        self._vision_static_mask = np.zeros(0, dtype=bool)
        self.pending_vision.clear()
        self._vision_stamp_ns = self._vision_wall = None
        self.pose_history.clear()
        self.scan_msg = None
        self.pending_scans.clear()
        if hasattr(self, 'pending_pointclouds'):
            self.pending_pointclouds.clear()
        self._scan_stamp_ns = None
        self._scan_world = None
        self._sensor_stopped = True
        self._last_thrust_ns = None
        self._last_applied_stamp_ns = None
        self.target_vessels.clear()  # old tracks refer to the pre-reset world
        self.send_thrust(0.0, 0.0, emergency=True)

    def scan_callback(self, msg: LaserScan):
        self.scan_msg = msg
        self.pending_scans.append(msg)

    def points_callback(self, msg: PointCloud2):
        self.pending_pointclouds.append(msg)

    def vision_callback(self, msg: PointCloud2):
        if msg.header.frame_id != self.base_frame:
            self.get_logger().warn('vision cloud has unexpected frame; dropping',
                                   throttle_duration_sec=5.0)
            return
        self.pending_vision.append((msg, time.monotonic()))

    def consume_vision(self):
        now_ns = self.get_clock().now().nanoseconds
        waiting = deque(maxlen=20)
        for entry in self.pending_vision:
            msg, received_wall = entry if isinstance(entry, tuple) else (entry, time.monotonic())
            stamp_ns = stamp_to_ns(msg.header.stamp)
            age = (now_ns - stamp_ns) * 1e-9
            if age < 0 or age > self.vision_memory:
                continue
            pose = self.pose_history.lookup(stamp_ns, self.pose_max_gap_ns)
            if pose is None:
                if age < self.odom_timeout:
                    waiting.append((msg, received_wall))
                continue
            tagged = any(field.name == 'static_hint' and field.datatype == PointField.FLOAT32
                         and field.count == 1 for field in msg.fields)
            fields = ('x', 'y', 'z', 'static_hint') if tagged else ('x', 'y', 'z')
            try:
                pts = pc2.read_points_numpy(msg, field_names=fields, skip_nans=False)
            except (ValueError, AssertionError, TypeError):
                self.get_logger().warn('invalid vision cloud; dropping', throttle_duration_sec=2.)
                continue
            raw_count = len(pts)
            pts = pts[np.all(np.isfinite(pts[:, :3]), axis=1)]
            if raw_count and not len(pts):
                continue
            previous = getattr(self, '_vision_stamp_ns', None)
            if previous is None or stamp_ns > previous:
                self._vision_stamp_ns = stamp_ns
                self._vision_wall = received_wall
            if len(pts):
                world = pose.rotation @ pts[:, :3].T.astype(np.float64) + pose.position[:, None]
                # Only the explicit 1.0 marker opts into static memory. Missing,
                # invalid, or unknown tags retain the legacy time-limited policy.
                static = pts[:, 3] == 1.0 if tagged else np.zeros(len(pts), dtype=bool)
                center = self.state[:2, 0] if self.state is not None else pose.position[:2]
                self.static_vision_memory.add(world[:2, static], center)
                if np.any(~static):
                    self.vision_memory_buffer.append((stamp_ns, world[:2, ~static]))
        self.pending_vision = waiting

    def target_odom_callback(self, msg: Odometry, topic):
        from neupan_wamv.tracking import target_from_odometry
        vessel = target_from_odometry(msg, topic, self.target_vessels.get(topic),
            self.get_clock().now().nanoseconds, self.target_timeout, self.map_frame)
        if vessel is not None:
            self.target_vessels[topic] = vessel

    def goal_callback(self, msg: PoseStamped):
        if self.state is None:
            self.get_logger().warn('goal received but no odometry yet, ignored')
            return

        p, q = msg.pose.position, msg.pose.orientation
        values = np.array([p.x, p.y, p.z, q.x, q.y, q.z, q.w], dtype=float)
        norm = np.linalg.norm(values[3:7])
        if (msg.header.frame_id != self.map_frame or not np.isfinite(values).all()
                or not math.isfinite(norm) or norm < 1e-12):
            self.get_logger().warn('goal requires a finite pose in the map frame; dropping',
                                   throttle_duration_sec=2.)
            return
        qx, qy, qz, qw = values[3:7] / norm
        goal_yaw = math.atan2(2*(qw*qz + qx*qy), 1 - 2*(qy*qy + qz*qz))
        goal = np.array([[msg.pose.position.x], [msg.pose.position.y], [goal_yaw]])

        self._anchor_active = False  # a real goal replaces the auto anchor
        self._rule_bent = False      # and any rule-shaped detour
        self._rule_bent_target = self._last_rule_bend_ns = None
        self._set_goal(goal)
        self.get_logger().info(
            f'new goal: ({goal[0,0]:.1f}, {goal[1,0]:.1f}, {goal_yaw:.2f}), path updated')

    # ---------------- control loop ----------------

    def vision_is_healthy(self, now_ns):
        """A valid empty detection counts; repeated or stale input does not."""
        if not getattr(self, 'require_vision', False):
            return True
        stamp = getattr(self, '_vision_stamp_ns', None)
        wall = getattr(self, '_vision_wall', None)
        if stamp is None or wall is None:
            return False
        return (0 <= (now_ns-stamp)*1e-9 <= self.vision_timeout
                and 0 <= time.monotonic()-wall <= self.vision_wall_timeout)

    def update_rule_detour(self, targets, infos, epoch_ns):
        """Track the maneuver's target, with ordinary hysteresis and urgent bypass."""
        candidates = {name: targets[name] for name, situation, role in infos
                      if situation == 'head_on' and role == 'give_way' and name in targets}
        if not candidates:
            if self._rule_bent:
                self._rule_bent = False
                self._rule_bent_target = self._last_rule_bend_ns = None
                if self.goal is not None:
                    self._set_goal(self.goal)
            return
        if self.goal is None:
            return
        own = self.state.reshape(-1)
        c, s = math.cos(own[2]), math.sin(own[2])
        own_velocity = np.array([[own[3]*c-own[4]*s], [own[3]*s+own[4]*c]])

        def risk(target):
            dcpa, tcpa = self.colregs.cpa(target.p-self.state[:2], target.v-own_velocity)
            return (tcpa if tcpa > 0 else math.inf, dcpa,
                    float(np.linalg.norm(target.p-self.state[:2])), target.name)

        selected = min(candidates.values(), key=risk)
        current = candidates.get(getattr(self, '_rule_bent_target', None))
        switch = not self._rule_bent or current is None
        if current is not None and selected.name != current.name:
            new_risk, old_risk = risk(selected), risk(current)
            urgent = new_risk[0] <= self.rule_switch_urgent_tcpa and new_risk[0]+1. < old_risk[0]
            last = getattr(self, '_last_rule_bend_ns', None)
            cooled = last is None or (epoch_ns-last)*1e-9 >= self.rule_switch_cooldown
            better = old_risk[2]-new_risk[2] >= self.rule_switch_margin or old_risk[0]-new_risk[0] >= 1.
            switch = urgent or (cooled and better)
        if switch:
            self._bend_path_starboard(selected)
            self._rule_bent = True
            self._rule_bent_target = selected.name
            self._last_rule_bend_ns = int(epoch_ns)

    def update_terminal_weights(self, give_way):
        """Prioritize settling near the goal without relaxing obstacle margins.

        The cruise clearance reward can balance position tracking outside the
        arrival region. Give-way encounters keep their original weighting;
        a 2 m hysteresis band avoids changing modes on every boundary crossing.
        """
        active = False
        if (self.terminal_approach_radius > 0 and self.goal is not None
                and self.state is not None and not self._anchor_active and not give_way):
            limit = self.terminal_approach_radius + (2.0 if self._terminal_active else 0.0)
            active = np.linalg.norm(self.goal[:2] - self.state[:2]) <= limit
        if active != self._terminal_active:
            self.planner.update_adjust_parameters(
                q_s=self._cruise_q_s * (self.terminal_pose_gain if active else 1.0),
                p_u=self._cruise_p_u * (self.terminal_speed_gain if active else 1.0))
            self._terminal_active = active

    def control_loop(self):
        if self.state is None or not self.goal_received:
            self.send_thrust(0.0, 0.0, emergency=True)
            return

        now_ns = self.get_clock().now().nanoseconds
        now_sec = now_ns * 1e-9
        odom_age = now_sec - self.last_odom_sec if self.last_odom_sec is not None else math.inf
        wall_age = time.monotonic() - self.last_odom_wall if self.last_odom_wall is not None else math.inf
        if not (0 <= odom_age <= self.odom_timeout and wall_age <= self.odom_wall_timeout):
            self._sensor_stopped = True
            self.send_thrust(0.0, 0.0, emergency=True)
            self.get_logger().warn('odometry is stale; thrust disabled', throttle_duration_sec=2.0)
            return

        points = None
        if getattr(self, 'use_3d_lidar', False):
            candidates = list(getattr(self, 'pending_pointclouds', []))
            waiting_clouds = deque(maxlen=10)
            for cloud_msg in candidates:
                cloud_stamp = stamp_to_ns(cloud_msg.header.stamp)
                cloud_age = now_sec - cloud_stamp * 1e-9
                if 0 <= cloud_age <= self.scan_timeout:
                    pose = self.pose_history.lookup(cloud_stamp, self.pose_max_gap_ns)
                    if pose is not None:
                        if self._scan_stamp_ns is None or self._scan_stamp_ns < cloud_stamp:
                            self._scan_world = self.pointcloud_to_points(cloud_msg, pose)
                            self._scan_stamp_ns = cloud_stamp
                    else:
                        waiting_clouds.append(cloud_msg)
            self.pending_pointclouds = waiting_clouds
        else:
            candidates = list(getattr(self, 'pending_scans', []))
            if not candidates and self.scan_msg is not None:
                candidates = [self.scan_msg]
            waiting_scans = deque(maxlen=10)
            for scan_msg in candidates:
                scan_stamp = stamp_to_ns(scan_msg.header.stamp)
                scan_age = now_sec - scan_stamp * 1e-9
                if 0 <= scan_age <= self.scan_timeout:
                    pose = self.pose_history.lookup(scan_stamp, self.pose_max_gap_ns)
                    if pose is not None:
                        if self._scan_stamp_ns is None or self._scan_stamp_ns < scan_stamp:
                            self._scan_world = self.scan_to_points(scan_msg, pose)
                            self._scan_stamp_ns = scan_stamp
                    else:
                        waiting_scans.append(scan_msg)
            self.pending_scans = waiting_scans
        # Keep the last transformed scan while a newer one waits for odometry.
        # An empty but fresh scan is still a valid observation.
        scan_valid = self._scan_stamp_ns is not None and (
            0 <= now_sec - self._scan_stamp_ns * 1e-9 <= self.scan_timeout)
        if scan_valid:
            points = self._scan_world
        if self.require_scan and not scan_valid:
            self._sensor_stopped = True
            self.send_thrust(0.0, 0.0, emergency=True)
            self.get_logger().warn('laser scan is stale or lacks a matching pose; thrust disabled',
                                   throttle_duration_sec=2.0)
            return
        # Finish all required-sensor checks before any recovery reset or path update.
        vision_points = self.fresh_vision_points_world()
        vision_degraded = not self.vision_is_healthy(now_ns)
        if vision_degraded and self.vision_loss_action == 'stop':
            self._sensor_stopped = True
            self.send_thrust(0., 0., emergency=True)
            self.get_logger().warn('required vision is stale; thrust disabled', throttle_duration_sec=2.)
            return
        if self._sensor_stopped:
            self.planner.reset()
            self._progress_anchor = None
            self._sensor_stopped = False

        # station-keeping: if waves push the boat too far off the auto anchor,
        # rebuild the short path from the drifted pose back to it (the stub
        # path alone cannot recover a multi-metre displacement)
        if self._anchor_active and self.goal is not None:
            adist = math.hypot(self.goal[0, 0] - self.state[0, 0],
                               self.goal[1, 0] - self.state[1, 0])
            if adist > 3.0:
                now = self.get_clock().now()
                if self._last_anchor_refresh is None or \
                        (now - self._last_anchor_refresh).nanoseconds * 1e-9 > 10.0:
                    self._last_anchor_refresh = now
                    self._set_goal(self.goal)
                    self.get_logger().info(
                        f'refreshing station-keeping anchor ({adist:.1f} m off)')

        # fuse the camera IPM obstacle points into the lidar cloud:
        # both are expressed in the world (map) frame before entering the planner
        static_points = np.zeros(0 if points is None else points.shape[1], dtype=bool)
        point_stamps = np.full(len(static_points), self._scan_stamp_ns or 0, dtype=np.int64)
        if vision_points is not None:
            points = vision_points if points is None else np.hstack([points, vision_points])
            static_points = np.concatenate((static_points, self._vision_static_mask))
            point_stamps = np.concatenate((point_stamps, self._vision_point_stamps_ns))
        # A visible surface sample does not describe the far side of an object.
        # For explicitly static known-size objects, a disk of twice the class
        # radius around each surface sample encloses its unobserved footprint.
        point_radii = np.zeros(len(static_points), dtype=float)
        point_radii[static_points] = (2*getattr(self, 'vision_static_object_radius', 0.)
                                     + getattr(self, 'vision_static_position_padding', 0.))

        # Drop target tracks whose odometry has gone silent: extrapolating a
        # dead track's last position+velocity is worse than having no track.
        now = self.get_clock().now()
        self.target_vessels = {
            t: v for t, v in self.target_vessels.items()
            if 0 <= (now.nanoseconds - v.stamp_ns) * 1e-9 < self.target_timeout
        }
        from neupan_wamv.tracking import align_targets, associate_points
        # The optimizer starts from own measured odometry, so project every
        # tracked obstacle to that epoch rather than mixing it with clock-now.
        epoch_ns = int(round(self.last_odom_sec*1e9))
        extrapolation = getattr(self, 'target_max_extrapolation', self.target_timeout)
        aligned_targets = align_targets(self.target_vessels, epoch_ns, now.nanoseconds,
                                        self.target_timeout, extrapolation)
        points, velocities, point_groups = associate_points(points, point_stamps,
            static_points, self.target_vessels, epoch_ns, now.nanoseconds,
            self.target_timeout, extrapolation, self.target_assoc_radius, self.state)
        self._obstacle_group_names = sorted(aligned_targets)

        # Rule samples guide a maneuver but are not a filled physical body.
        # Keep each known-size fresh target as a separate moving disk even when
        # its surface is unseen or its CPA/rule latch has just been released.
        target_radius = getattr(self, 'target_footprint_radius', 0.)
        if target_radius > 0 and aligned_targets:
            bodies = [aligned_targets[name] for name in self._obstacle_group_names]
            # Association gates may include echoes outside the known hull.
            # Keep them with policy samples so each center disk owns its slot.
            point_groups = np.where(point_groups >= 0,
                                    point_groups + len(bodies), point_groups)
            bp = np.hstack([target.p for target in bodies])
            bv = np.hstack([target.v for target in bodies])
            bg = np.arange(len(bodies), dtype=np.int64)
            br = np.full(len(bodies), target_radius
                         + getattr(self, 'target_footprint_padding', 0.))
            points = bp if points is None else np.hstack((points, bp))
            velocities = bv if velocities is None else np.hstack((velocities, bv))
            point_groups = np.r_[point_groups, bg]
            point_radii = np.r_[point_radii, br]

        # COLREGs: append rule-shaped virtual obstacle points (with velocity)
        # for target vessels, keeping points/velocities column-aligned.
        self._colregs_points = None
        self._colregs_infos = []
        if self.colregs is not None and aligned_targets:
            cp, cv, infos, cp_names = self.colregs.virtual_points(
                self.state, list(aligned_targets.values()), return_groups=True)
            self._colregs_infos = infos
            for name, situation, role in infos:
                if situation != 'no_risk':
                    self.get_logger().info(
                        f'COLREGs: {name} -> {situation} ({role})',
                        throttle_duration_sec=1.0)
            if cp is not None:
                group_ids = {name: i for i, name in enumerate(self._obstacle_group_names)}
                virtual_groups = np.array([group_ids[name] for name in cp_names], dtype=np.int64)
                if target_radius > 0:
                    # Preserve body and auxiliary representatives separately
                    # under finite budgets; a ring point cannot stand in for a hull.
                    virtual_groups += len(aligned_targets)
                if points is None:
                    points, velocities = cp, cv
                    point_groups = virtual_groups
                    point_radii = np.zeros(cp.shape[1])
                else:
                    points = np.hstack([points, cp])
                    velocities = np.hstack([velocities, cv])
                    point_groups = np.concatenate((point_groups, virtual_groups))
                    point_radii = np.r_[point_radii, np.zeros(cp.shape[1])]
                self._colregs_points = cp

        self._last_points_world = points  # kept for the anti-stall re-route

        # Rule 8(e): slacken speed while a give-way encounter is engaged --
        # closing at full speed plus the target's speed squeezes the maneuver
        # into a panicked reverse/spin. Restore cruise speed once cleared.
        give_way = any(role == 'give_way' for _, _, role in self._colregs_infos)
        target_speed = self.colregs_slow_speed if give_way else self.planner_ref_speed
        if vision_degraded:
            target_speed = min(target_speed, self.vision_loss_slow_speed)
        if abs(target_speed - self._current_ref_speed) > 1e-6:
            self.planner.set_reference_speed(target_speed)
            self._current_ref_speed = target_speed
            self.get_logger().info(
                f'COLREGs: reference speed -> {target_speed:.1f} m/s '
                f'({"give-way, slowing" if give_way else "clear, resuming"})')

        # Rule 14: bend the REFERENCE itself to starboard for a head-on
        # give-way encounter. Virtual points alone leave the straight
        # reference pulling through the encounter, so tracking and avoidance
        # fight until the planner panics (reverse/spin). A bent reference
        # makes both agree on the side; the keep-clear ring stays as guard.
        self.update_rule_detour(aligned_targets, self._colregs_infos, epoch_ns)
        self.update_terminal_weights(give_way=give_way or vision_degraded)
        try:
            action, info = self.planner(self.state.copy(), points, velocities,
                                       point_groups=point_groups, point_radii=point_radii)
        except Exception as e:
            self.get_logger().error(f'planner failed: {e}, sending zero thrust')
            self.send_thrust(0.0, 0.0, emergency=True)
            return

        if info['arrive']:
            # active braking: zero thrust at ~2 m/s just coasts 10-20 m past
            # the goal on water. Brake proportional to the surplus speed until
            # nearly stopped, then idle.
            u = self.state[3, 0]
            if abs(u) > self.arrive_brake_u_min:
                brake = float(np.clip(-self.arrive_brake_gain * u,
                                      -self.arrive_brake_max, self.arrive_brake_max))
                self.send_thrust(brake, brake)
                self.get_logger().info(
                    f'arrived, braking: u={u:.2f} m/s, thrust={brake:.0f} N',
                    throttle_duration_sec=1.0)
            else:
                self.send_thrust(0.0, 0.0)
                self.get_logger().info('arrived at the goal', throttle_duration_sec=5.0)
        elif info['stop']:
            self.send_thrust(0.0, 0.0, emergency=True)
            self.get_logger().warn(
                f'planner stop: min distance {self.planner.min_distance:.2f} below threshold',
                throttle_duration_sec=2.0)
        else:
            self.send_thrust(action[0, 0], action[1, 0])

        self.publish_visualization(info)
        self.check_stall_and_reroute()

    def _bend_path_starboard(self, tgt):
        """Bend the reference around the target on the starboard side.

        Three waypoints: an early turn point so the lateral offset is built
        BEFORE reaching the target's neighbourhood (a waypoint placed at the
        target only completes the descent right at the meeting point, which
        is how the boat used to get squeezed), a lane point abeam of the
        target holding the offset through the pass, and the goal.
        """
        x, y, psi = self.state[0, 0], self.state[1, 0], self.state[2, 0]
        gx, gy = self.goal[0, 0], self.goal[1, 0]
        gd = math.hypot(gx - x, gy - y)
        dirx, diry = ((gx - x) / gd, (gy - y) / gd) if gd > 1e-6 else (math.cos(psi), math.sin(psi))
        perpx, perpy = diry, -dirx  # right (starboard) of the own->goal line
        off = self.rule_detour_offset
        dist_tgt = math.hypot(tgt.p[0, 0] - x, tgt.p[1, 0] - y)
        lead = min(10.0, 0.4 * dist_tgt)
        waypoints = [
            np.array([[x], [y], [psi]]),
            np.array([[x + dirx * lead + perpx * off],
                      [y + diry * lead + perpy * off],
                      [psi]]),
            np.array([[tgt.p[0, 0] + perpx * off],
                      [tgt.p[1, 0] + perpy * off],
                      [math.atan2(gy - (tgt.p[1, 0] + perpy * off),
                                  gx - (tgt.p[0, 0] + perpx * off))]]),
            self.goal.copy(),
        ]
        self.planner.update_initial_path_from_waypoints(waypoints)
        self.planner.reset()
        self.get_logger().warn(
            f'COLREGs head-on: reference bent to starboard '
            f'(offset {off:.1f} m, lane via ({tgt.p[0,0]+perpx*off:.1f}, '
            f'{tgt.p[1,0]+perpy*off:.1f}))')
        self.publish_initial_path()

    def check_stall_and_reroute(self):
        """Escape the head-on deadlock.

        An obstacle dead ahead can balance the tracking and avoidance
        gradients, leaving the boat oscillating fore/aft (local minimum of
        the local planner). Detect no-progress and bend the reference path
        around the blocker with a lateral waypoint on the emptier side.
        """
        if self.goal is None or self.state is None or self._rule_bent:
            return  # the rule-shaped detour IS the maneuver; don't second-guess it
        if any(role == 'give_way' for _, _, role in self._colregs_infos):
            return  # giving way to a vessel IS the current maneuver
            # (e.g. slowing/waiting out a crossing must not trigger a re-route)
        now = self.get_clock().now()
        x, y, psi = self.state[0, 0], self.state[1, 0], self.state[2, 0]
        gx, gy = self.goal[0, 0], self.goal[1, 0]
        goal_dist = math.hypot(gx - x, gy - y)

        if self._progress_anchor is None:
            self._progress_anchor = (goal_dist, now)
            return
        adist, at = self._progress_anchor
        # progress means the DISTANCE TO GOAL shrinks -- mere motion does not
        # count (an avoidance spiral or a slow retreat moves plenty without
        # ever getting anywhere)
        if goal_dist < adist - self.stall_move:
            self._progress_anchor = (goal_dist, now)
            return

        if goal_dist < self.stall_goal_dist:
            self._progress_anchor = (goal_dist, now)  # near-goal station keeping is fine
            return
        if (now - at).nanoseconds * 1e-9 < self.stall_time:
            return
        if self._last_reroute is not None and \
                (now - self._last_reroute).nanoseconds * 1e-9 < self.reroute_cooldown:
            return

        pts = self._last_points_world
        if pts is None or pts.shape[1] == 0:
            self.get_logger().warn('stalled but no obstacle points known, cannot re-route')
            self._progress_anchor = (goal_dist, now)
            return

        # blockers: fused obstacle points in the corridor ahead (base frame)
        c, s = math.cos(psi), math.sin(psi)
        rel = np.array([[c, s], [-s, c]]) @ (pts - np.array([[x], [y]]))
        ahead = (rel[0] > 0.5) & (rel[0] < 12.0) & (np.abs(rel[1]) < 2.5)
        if not np.any(ahead):
            self.get_logger().warn('stalled with empty corridor ahead, cannot re-route')
            self._progress_anchor = (goal_dist, now)
            return

        corridor = rel[:, ahead]
        blocker = corridor[:, np.argmin(corridor[0])]

        # pick the side with more room: nearest obstacle on each side
        left = corridor[1][corridor[1] > 0]
        right = corridor[1][corridor[1] < 0]
        left_clear = left.min() if left.size else np.inf
        right_clear = -right.max() if right.size else np.inf
        side = 1.0 if left_clear >= right_clear else -1.0

        # escape waypoint: lateral shift from the blocker, perpendicular to
        # the current->goal line, in the world frame
        wx, wy = x + c * blocker[0] - s * blocker[1], y + s * blocker[0] + c * blocker[1]
        dirx, diry = (gx - x) / goal_dist, (gy - y) / goal_dist
        esc = np.array([wx, wy]) + side * self.reroute_offset * np.array([-diry, dirx])
        esc_yaw = math.atan2(gy - esc[1], gx - esc[0])

        waypoints = [np.array([[x], [y], [psi]]),
                     np.array([[esc[0]], [esc[1]], [esc_yaw]]),
                     self.goal.copy()]
        self.planner.update_initial_path_from_waypoints(waypoints)
        self.planner.reset()
        self._last_reroute = now
        self._progress_anchor = (goal_dist, now)
        self.get_logger().warn(
            f'stall detected {goal_dist:.1f} m from goal: re-route via '
            f'{"left" if side > 0 else "right"} waypoint ({esc[0]:.1f}, {esc[1]:.1f})')
        self.publish_initial_path()

    def fresh_vision_points_world(self):
        """Return (2, N) remembered vision obstacle points in the world frame.

        Static detections stay in the bounded local map across blind turns.
        Dynamic and unclassified detections retain the time-limited policy.
        Empty frames are not evidence that a known obstacle disappeared.
        """
        if not self.enable_vision_fusion:
            return None
        self.consume_vision()
        self.prune_vision_memory(self.get_clock().now())
        batches = [p for _, p in self.vision_memory_buffer]
        transient_count = sum(p.shape[1] for p in batches)
        static = self.static_vision_memory.points()
        if static is not None:
            batches.append(static)
        self._vision_static_mask = np.concatenate((
            np.zeros(transient_count, dtype=bool),
            np.ones(0 if static is None else static.shape[1], dtype=bool)))
        self._vision_point_stamps_ns = np.concatenate((
            *(np.full(p.shape[1], stamp, dtype=np.int64) for stamp, p in self.vision_memory_buffer),
            np.full(0 if static is None else static.shape[1],
                    int(round(getattr(self, 'last_odom_sec', None)*1e9))
                    if getattr(self, 'last_odom_sec', None) is not None else 0,
                    dtype=np.int64)))
        return np.hstack(batches) if batches else None

    def prune_vision_memory(self, now):
        self.vision_memory_buffer = [
            (t, p) for t, p in self.vision_memory_buffer
            if 0 <= (now.nanoseconds - t) * 1e-9 < self.vision_memory
        ]
        if self.state is not None:
            self.static_vision_memory.prune(self.state[:2, 0])

    def scan_to_points(self, msg: LaserScan, pose=None):
        if pose is None:
            pose = self.pose_history.lookup(stamp_to_ns(msg.header.stamp), self.pose_max_gap_ns)
        if pose is None:
            return None
        ranges = np.asarray(msg.ranges, dtype=np.float64)
        range_max = min(msg.range_max, self.scan_range_max)
        angles = msg.angle_min + np.arange(ranges.size) * msg.angle_increment
        valid = (np.isfinite(ranges) & (ranges >= msg.range_min)
                 & (ranges < range_max - 0.02)
                 & (angles > self.scan_angle_range[0]) & (angles < self.scan_angle_range[1]))
        ranges, angles = ranges[valid][::self.scan_downsample], angles[valid][::self.scan_downsample]
        if not len(ranges):
            return None
        angles = angles + self.scan_offset[2]
        base = np.vstack([ranges * np.cos(angles) + self.scan_offset[0],
                          ranges * np.sin(angles) + self.scan_offset[1],
                          np.full_like(ranges, self.scan_height)])
        return (pose.rotation @ base + pose.position[:, None])[:2]

    def pointcloud_to_points(self, msg: PointCloud2, pose=None):
        """Filter 3D LiDAR PointCloud2 into 2D world XY via clearance bandpass."""
        if pose is None:
            pose = self.pose_history.lookup(stamp_to_ns(msg.header.stamp), self.pose_max_gap_ns)
        if pose is None:
            return None
        try:
            pts = pc2.read_points_numpy(msg, field_names=('x', 'y', 'z'), skip_nans=False)
        except (ValueError, AssertionError, TypeError):
            return None
        lidar_offset = (self.scan_offset[0], self.scan_offset[1], self.scan_height)
        xy, stats = filter_3d_pointcloud_world(
            pts,
            pose,
            lidar_offset=lidar_offset,
            z_min=getattr(self, 'lidar_clearance_z_min', 0.15),
            z_max=getattr(self, 'lidar_clearance_z_max', 2.50),
            range_max=min(60.0, self.scan_range_max),
            grid_cell=getattr(self, 'lidar_grid_cell', 0.25),
            return_stats=True,
        )
        self._last_lidar_filter_stats = stats
        return xy

    def applied_thrust_callback(self, msg):
        thrust = np.array([msg.vector.x, msg.vector.y])
        if not np.all(np.isfinite(thrust)):
            return
        stamp_ns = stamp_to_ns(msg.header.stamp)
        age = (self.get_clock().now().nanoseconds - stamp_ns) * 1e-9
        if not 0 <= age <= self.odom_timeout:
            return  # reject feedback from before a world reset or a dead relay
        if self._last_applied_stamp_ns is not None and stamp_ns < self._last_applied_stamp_ns:
            return
        self._last_applied_stamp_ns = stamp_ns
        self.planner.set_applied_control(thrust)
        if self._last_thrust_ns is None or stamp_ns >= self._last_thrust_ns:
            changed = not np.array_equal(thrust, self._last_thrust)
            self._last_thrust = thrust
            # Repeated feedback of an unchanged command is not a new ramp step.
            if changed or self._last_thrust_ns is None:
                self._last_thrust_ns = stamp_ns

    def send_thrust(self, left, right, emergency=False):
        if not rclpy.ok():
            return
        now = self.get_clock().now()
        thrust = np.array([left, right], dtype=float)
        if emergency or not np.all(np.isfinite(thrust)):
            thrust = np.zeros(2)
        else:
            limits = self.planner.robot.speed_bound.ravel()
            thrust = np.clip(thrust, -limits, limits)
            elapsed = self.planner.dt if self._last_thrust_ns is None else max(
                0.0, min(self.planner.dt, (now.nanoseconds-self._last_thrust_ns)*1e-9))
            delta = self.planner.robot.acce_bound.ravel() * elapsed / self.planner.dt
            thrust = np.clip(thrust, self._last_thrust-delta, self._last_thrust+delta)
        try:
            msg = Vector3Stamped()
            msg.header.stamp = now.to_msg()
            msg.vector.x, msg.vector.y = map(float, thrust)
            self.command_pub.publish(msg)
            self._last_thrust = thrust
            self._last_thrust_ns = now.nanoseconds
        except rclpy.exceptions.InvalidHandle:
            pass  # node is shutting down
        except Exception:
            # context invalidated during ctrl-c: publish errors are noise then,
            # but a genuine failure with a live context must not be swallowed
            if rclpy.ok():
                raise

    def stop(self):
        self.timer.cancel()
        self.send_thrust(0.0, 0.0, emergency=True)

    # ---------------- TF / visualization ----------------

    def broadcast_tf(self, odom_msg: Odometry):
        t = TransformStamped()
        t.header.stamp = odom_msg.header.stamp
        t.header.frame_id = self.map_frame
        t.child_frame_id = self.base_frame
        t.transform.translation.x = odom_msg.pose.pose.position.x
        t.transform.translation.y = odom_msg.pose.pose.position.y
        t.transform.translation.z = odom_msg.pose.pose.position.z
        t.transform.rotation = odom_msg.pose.pose.orientation
        self.tf_broadcaster.sendTransform(t)

    def states_to_path(self, state_list):
        path = Path()
        path.header.frame_id = self.map_frame
        path.header.stamp = self.get_clock().now().to_msg()
        for s in state_list:
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x = float(s[0, 0])
            pose.pose.position.y = float(s[1, 0])
            qx, qy, qz, qw = quaternion_from_yaw(float(s[2, 0]))
            pose.pose.orientation.z = qz
            pose.pose.orientation.w = qw
            path.poses.append(pose)
        return path

    def publish_initial_path(self):
        if self.planner.initial_path is not None:
            self.initial_path_pub.publish(self.states_to_path(self.planner.initial_path))

    def publish_visualization(self, info):
        if 'ref_state_list' in info:
            self.ref_path_pub.publish(self.states_to_path(info['ref_state_list']))
        if 'opt_state_list' in info:
            self.opt_path_pub.publish(self.states_to_path(info['opt_state_list']))

        markers = MarkerArray()
        stamp = self.get_clock().now().to_msg()

        markers.markers.append(self.points_marker(
            0, self.planner.dune_points, (0.0, 0.6, 1.0), 0.25, stamp))   # dune: blue
        markers.markers.append(self.points_marker(
            1, self.planner.nrmp_points, (1.0, 0.2, 0.2), 0.4, stamp))    # nrmp: red
        markers.markers.append(self.footprint_marker(2, stamp))
        # COLREGs virtual points: magenta/purple, distinct from sensor obstacles
        markers.markers.append(self.points_marker(
            3, getattr(self, '_colregs_points', None), (0.8, 0.0, 0.8), 0.5, stamp))

        self.marker_pub.publish(markers)

    def points_marker(self, mid, points, color, scale, stamp):
        m = Marker()
        m.header.frame_id = self.map_frame
        m.header.stamp = stamp
        m.ns = 'neupan'
        m.id = mid
        m.type = Marker.SPHERE_LIST
        m.action = Marker.ADD
        m.scale.x = m.scale.y = m.scale.z = scale
        m.color.r, m.color.g, m.color.b = color
        m.color.a = 0.9
        m.pose.orientation.w = 1.0
        if points is not None:
            for i in range(points.shape[1]):
                m.points.append(Point(x=float(points[0, i]), y=float(points[1, i]), z=0.1))
        return m

    def footprint_marker(self, mid, stamp):
        m = Marker()
        m.header.frame_id = self.map_frame
        m.header.stamp = stamp
        m.ns = 'neupan'
        m.id = mid
        m.type = Marker.LINE_STRIP
        m.action = Marker.ADD
        m.scale.x = 0.08
        m.color.g, m.color.a = 1.0, 0.9
        m.pose.orientation.w = 1.0
        if self.state is not None:
            x, y, psi = self.state[0, 0], self.state[1, 0], self.state[2, 0]
            R = np.array([[math.cos(psi), -math.sin(psi)], [math.sin(psi), math.cos(psi)]])
            verts = R @ self.planner.robot.vertices + np.array([[x], [y]])
            for i in list(range(verts.shape[1])) + [0]:
                m.points.append(Point(x=float(verts[0, i]), y=float(verts[1, i]), z=0.1))
        return m


def main(args=None):
    run_stoppable_node(NeupanWamvNode, args)


if __name__ == '__main__':
    main()
