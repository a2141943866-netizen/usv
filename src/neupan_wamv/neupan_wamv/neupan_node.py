"""
NeuPAN 3-DOF MPC bridge node for the WAM-V USV in Gazebo.

Subscribes:
    /wamv/ground_truth/odometry  (nav_msgs/Odometry)   -- full 6-dim state
    /wamv/sensors/front_lidar/scan (sensor_msgs/LaserScan) -- obstacle points
    /goal_pose                   (geometry_msgs/PoseStamped) -- RViz 2D Goal Pose

Publishes:
    /wamv/thrusters/left/thrust  (std_msgs/Float64)    -- MPC thrust command (N)
    /wamv/thrusters/right/thrust (std_msgs/Float64)
    /neupan/initial_path         (nav_msgs/Path)
    /neupan/ref_trajectory       (nav_msgs/Path)
    /neupan/opt_trajectory       (nav_msgs/Path)
    /neupan/markers              (visualization_msgs/MarkerArray)
    TF: map -> wamv/base_link
"""

import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

from rclpy.executors import ExternalShutdownException

from std_msgs.msg import Float64
from sensor_msgs.msg import LaserScan, PointCloud2
from sensor_msgs_py import point_cloud2 as pc2
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped, TransformStamped, Point
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import TransformBroadcaster

from neupan import neupan
from neupan.util import downsample_decimation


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
        self.declare_parameter('left_thrust_topic', '/wamv/thrusters/left/thrust')
        self.declare_parameter('right_thrust_topic', '/wamv/thrusters/right/thrust')
        self.declare_parameter('goal_topic', '/goal_pose')
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('base_frame', 'wamv/base_link')
        self.declare_parameter('scan_offset', [0.7, 0.0, 0.0])  # lidar pose in base frame
        self.declare_parameter('scan_angle_min', -3.14)
        self.declare_parameter('scan_angle_max', 3.14)
        self.declare_parameter('scan_downsample', 6)
        self.declare_parameter('scan_range_max', 100.0)  # additional range clipping
        self.declare_parameter('require_goal', True)     # wait for /goal_pose before moving
        # active braking on arrival: T = -gain * u (N per thruster), |T| <= brake_max,
        # disabled below u_min to avoid dithering against wave drift
        self.declare_parameter('arrive_brake_gain', 100.0)
        self.declare_parameter('arrive_brake_max', 250.0)
        self.declare_parameter('arrive_brake_u_min', 0.1)
        self.declare_parameter('publish_tf', True)
        # vision fusion: append camera IPM obstacle points to the lidar cloud
        self.declare_parameter('enable_vision_fusion', True)
        self.declare_parameter('vision_topic', '/wamv/perception/vision_obstacles')
        # s, how long a world-frame vision detection is remembered. Buoys are
        # static, so a detection stays valid while the obstacle is temporarily
        # out of the camera view mid-maneuver; without this memory the planner
        # forgets a buoy as soon as the boat turns away from it.
        self.declare_parameter('vision_memory', 5.0)
        # COLREGs: inject rule-shaped virtual obstacle points for target vessels
        self.declare_parameter('enable_colregs', True)
        self.declare_parameter('target_odom_topics', [''])  # ground-truth odom of target vessels
        self.declare_parameter('colregs_always_give_way', True)  # cautious USV: always avoid
        self.declare_parameter('colregs_d_safe', 14.0)
        self.declare_parameter('colregs_t_horizon', 20.0)
        # keep-clear ring radius around a tracked vessel's hull. Must satisfy
        # R >= d_max + hull_margin, otherwise the planner's own d_max buffer
        # overrides the ring and lets the own ship skim the target's side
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

        # ---------------- planner ----------------
        self.planner = neupan.init_from_yaml(config)
        self.get_logger().info(
            f'NeuPAN 3-DOF planner loaded: kinematics={self.planner.robot.kinematics}, '
            f'T={self.planner.T}, dt={self.planner.dt}'
        )

        self.state = None       # (6, 1): x, y, psi, u, v, r
        self.scan_msg = None
        self.goal_received = not self.require_goal

        self.enable_vision_fusion = self.get_parameter('enable_vision_fusion').value
        self.vision_memory = self.get_parameter('vision_memory').value
        # static-obstacle memory: (stamp, (2, N) world-frame points) entries
        self.vision_memory_buffer = []

        self.last_odom_sec = None  # to detect Gazebo world reset (sim time jump back)

        # COLREGs layer + target vessel tracking
        self.enable_colregs = self.get_parameter('enable_colregs').value
        self.target_assoc_radius = self.get_parameter('target_assoc_radius').value
        self.target_timeout = self.get_parameter('target_timeout').value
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
        self.create_subscription(
            PoseStamped, self.get_parameter('goal_topic').value, self.goal_callback, 10)
        if self.enable_vision_fusion:
            self.create_subscription(
                PointCloud2, self.get_parameter('vision_topic').value,
                self.vision_callback, sensor_qos)
        if self.enable_colregs:
            from neupan_wamv.colregs import TargetVessel
            self._TargetVessel = TargetVessel
            for topic in self.get_parameter('target_odom_topics').value:
                if topic:
                    self.create_subscription(
                        Odometry, topic,
                        lambda m, t=topic: self.target_odom_callback(m, t), 10)

        self.left_pub = self.create_publisher(
            Float64, self.get_parameter('left_thrust_topic').value, 10)
        self.right_pub = self.create_publisher(
            Float64, self.get_parameter('right_thrust_topic').value, 10)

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
        # detect a Gazebo world reset (sim time jumps backwards) and drop the
        # stale goal, otherwise the boat immediately races back to the old goal
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.last_odom_sec is not None and stamp < self.last_odom_sec - 0.5:
            self.on_world_reset()
        self.last_odom_sec = stamp

        p = msg.pose.pose.position
        yaw = yaw_from_quaternion(msg.pose.pose.orientation)
        tw = msg.twist.twist  # body-frame twist (gz OdometryPublisher child frame)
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
            self.broadcast_tf(msg)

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
        self._progress_anchor = None
        self._anchor_active = False
        self._need_anchor = True  # re-anchor at the reset pose
        self.planner.reset()
        self.vision_memory_buffer.clear()
        self.target_vessels.clear()  # old tracks refer to the pre-reset world
        self.send_thrust(0.0, 0.0)

    def scan_callback(self, msg: LaserScan):
        self.scan_msg = msg

    def vision_callback(self, msg: PointCloud2):
        # Transform into the world frame NOW, with the pose at detection time;
        # deferring the transform would drag the points along with the boat's
        # motion as the pose evolves.
        if self.state is None:
            return
        pts = pc2.read_points_numpy(msg, field_names=('x', 'y'), skip_nans=True)
        now = self.get_clock().now()
        if pts.shape[0] > 0:
            base = pts.T.astype(np.float64)
            x, y, psi = self.state[0, 0], self.state[1, 0], self.state[2, 0]
            R = np.array([[math.cos(psi), -math.sin(psi)],
                          [math.sin(psi), math.cos(psi)]])
            world = R @ base + np.array([[x], [y]])
            self.vision_memory_buffer.append((now, world))
        self.prune_vision_memory(now)

    def target_odom_callback(self, msg: Odometry, topic):
        # target vessel pose is in the world frame; gz twist is body-frame, so
        # rotate it into the world frame to get the world velocity vector
        p = msg.pose.pose.position
        yaw = yaw_from_quaternion(msg.pose.pose.orientation)
        vb = msg.twist.twist.linear
        c, s = math.cos(yaw), math.sin(yaw)
        vx = c * vb.x - s * vb.y
        vy = s * vb.x + c * vb.y
        vessel = self._TargetVessel(p.x, p.y, vx, vy, name=topic)
        vessel.stamp = self.get_clock().now()  # receipt time, for staleness eviction
        self.target_vessels[topic] = vessel

    def goal_callback(self, msg: PoseStamped):
        if self.state is None:
            self.get_logger().warn('goal received but no odometry yet, ignored')
            return

        goal_yaw = yaw_from_quaternion(msg.pose.orientation)
        goal = np.array([[msg.pose.position.x], [msg.pose.position.y], [goal_yaw]])

        self._anchor_active = False  # a real goal replaces the auto anchor
        self._rule_bent = False      # and any rule-shaped detour
        self._set_goal(goal)
        self.get_logger().info(
            f'new goal: ({goal[0,0]:.1f}, {goal[1,0]:.1f}, {goal_yaw:.2f}), path updated')

    # ---------------- control loop ----------------

    def control_loop(self):
        if self.state is None or not self.goal_received:
            return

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

        points = None
        if self.scan_msg is not None:
            points = self.scan_to_points(self.scan_msg)

        # fuse the camera IPM obstacle points into the lidar cloud:
        # both are expressed in the world (map) frame before entering the planner
        vision_points = self.fresh_vision_points_world()
        if vision_points is not None:
            points = vision_points if points is None else np.hstack([points, vision_points])

        # Drop target tracks whose odometry has gone silent: extrapolating a
        # dead track's last position+velocity is worse than having no track.
        now = self.get_clock().now()
        self.target_vessels = {
            t: v for t, v in self.target_vessels.items()
            if (now - v.stamp).nanoseconds * 1e-9 < self.target_timeout
        }

        # Dynamic association: sensor points (lidar + vision) gated to a
        # tracked target inherit that target's velocity. Without this the
        # planner's time extrapolation freezes the real echo of a moving
        # vessel in place and only the COLREGs virtual points would move --
        # a contradictory double representation of the same boat.
        velocities = None
        if points is not None and self.target_vessels:
            velocities = np.zeros((2, points.shape[1]))
            r2 = self.target_assoc_radius ** 2
            for tgt in self.target_vessels.values():
                near = ((points[0] - tgt.p[0, 0]) ** 2
                        + (points[1] - tgt.p[1, 0]) ** 2) < r2
                velocities[:, near] = tgt.v

        # COLREGs: append rule-shaped virtual obstacle points (with velocity)
        # for target vessels, keeping points/velocities column-aligned.
        self._colregs_points = None
        self._colregs_infos = []
        if self.colregs is not None and self.target_vessels:
            cp, cv, infos = self.colregs.virtual_points(
                self.state, list(self.target_vessels.values()))
            self._colregs_infos = infos
            for name, situation, role in infos:
                if situation != 'no_risk':
                    self.get_logger().info(
                        f'COLREGs: {name} -> {situation} ({role})',
                        throttle_duration_sec=1.0)
            if cp is not None:
                # protect COLREGs points from NeuPAN's down-sampling: decimate
                # only the sensor cloud so the keep-clear ring is never thinned
                budget = self.planner.dune_max_num - cp.shape[1]
                if points is not None and points.shape[1] > budget > 0:
                    points = downsample_decimation(points, budget)
                    if velocities is not None:
                        velocities = downsample_decimation(velocities, budget)
                if points is None:
                    points, velocities = cp, cv
                else:
                    if velocities is None:
                        velocities = np.zeros((2, points.shape[1]))
                    points = np.hstack([points, cp])
                    velocities = np.hstack([velocities, cv])
                self._colregs_points = cp

        self._last_points_world = points  # kept for the anti-stall re-route

        # Rule 8(e): slacken speed while a give-way encounter is engaged --
        # closing at full speed plus the target's speed squeezes the maneuver
        # into a panicked reverse/spin. Restore cruise speed once cleared.
        give_way = any(role == 'give_way' for _, _, role in self._colregs_infos)
        target_speed = self.colregs_slow_speed if give_way else self.planner_ref_speed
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
        head_on_gw = any(sit == 'head_on' and role == 'give_way'
                         for _, sit, role in self._colregs_infos)
        if head_on_gw and not self._rule_bent and self.goal is not None:
            tgt = next(iter(self.target_vessels.values()), None)
            if tgt is not None:
                self._bend_path_starboard(tgt)
                self._rule_bent = True
        elif not head_on_gw and self._rule_bent:
            self._rule_bent = False
            if self.goal is not None:
                self._set_goal(self.goal)  # restore the straight path
                self.get_logger().info('COLREGs: encounter cleared, straight path restored')

        try:
            action, info = self.planner(self.state.copy(), points, velocities)
        except Exception as e:
            self.get_logger().error(f'planner failed: {e}, sending zero thrust')
            self.send_thrust(0.0, 0.0)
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
            self.send_thrust(0.0, 0.0)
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
        dirx, diry = (gx - x) / gd, (gy - y) / gd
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

        The camera sees a buoy only while it is in view; since the obstacles
        are static, detections are kept in a world-frame memory for
        vision_memory seconds so the planner does not forget a buoy while
        maneuvering around something else. Empty frames must not erase the
        memory -- absence of detection is not absence of obstacle.
        """
        if not self.enable_vision_fusion:
            return None
        self.prune_vision_memory(self.get_clock().now())
        if not self.vision_memory_buffer:
            return None
        return np.hstack([p for _, p in self.vision_memory_buffer])

    def prune_vision_memory(self, now):
        self.vision_memory_buffer = [
            (t, p) for t, p in self.vision_memory_buffer
            if (now - t).nanoseconds * 1e-9 < self.vision_memory
        ]

    def scan_to_points(self, msg: LaserScan):
        ranges = np.nan_to_num(np.array(msg.ranges, dtype=np.float64),
                               nan=msg.range_max, posinf=msg.range_max)
        range_max = min(msg.range_max, self.scan_range_max)
        scan = {
            'ranges': ranges,
            'angle_min': msg.angle_min,
            'angle_max': msg.angle_max,
            'range_min': msg.range_min,
            'range_max': range_max,
        }
        return self.planner.scan_to_point(
            self.state[0:3],
            scan,
            scan_offset=self.scan_offset,
            angle_range=self.scan_angle_range,
            down_sample=self.scan_downsample,
        )

    def send_thrust(self, left, right):
        if not rclpy.ok():
            return
        try:
            self.left_pub.publish(Float64(data=float(left)))
            self.right_pub.publish(Float64(data=float(right)))
        except rclpy.exceptions.InvalidHandle:
            pass  # node is shutting down
        except Exception:
            # context invalidated during ctrl-c: publish errors are noise then,
            # but a genuine failure with a live context must not be swallowed
            if rclpy.ok():
                raise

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
    rclpy.init(args=args)
    node = NeupanWamvNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.send_thrust(0.0, 0.0)
        node.destroy_node()


if __name__ == '__main__':
    main()
