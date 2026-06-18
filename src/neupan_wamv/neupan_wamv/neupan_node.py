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
from rclpy.time import Time

from std_msgs.msg import Float64
from sensor_msgs.msg import LaserScan, PointCloud2
from sensor_msgs_py import point_cloud2 as pc2
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped, TransformStamped, Point
from visualization_msgs.msg import Marker, MarkerArray
from tf2_ros import TransformBroadcaster

from neupan import neupan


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
        self.declare_parameter('publish_tf', True)
        # vision fusion: append camera IPM obstacle points to the lidar cloud
        self.declare_parameter('enable_vision_fusion', True)
        self.declare_parameter('vision_topic', '/wamv/perception/vision_obstacles')
        self.declare_parameter('vision_timeout', 0.5)    # s, drop stale detections
        # COLREGs: inject rule-shaped virtual obstacle points for target vessels
        self.declare_parameter('enable_colregs', True)
        self.declare_parameter('target_odom_topics', [''])  # ground-truth odom of target vessels
        self.declare_parameter('colregs_always_give_way', True)  # cautious USV: always avoid
        self.declare_parameter('colregs_d_safe', 8.0)
        self.declare_parameter('colregs_t_horizon', 20.0)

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
        self.vision_timeout = self.get_parameter('vision_timeout').value
        self.vision_points_base = None  # (2, N) obstacle points in the base frame
        self.vision_stamp = None

        self.last_odom_sec = None  # to detect Gazebo world reset (sim time jump back)

        # COLREGs layer + target vessel tracking
        self.enable_colregs = self.get_parameter('enable_colregs').value
        self.colregs = None
        self.target_vessels = {}  # topic -> TargetVessel (world frame)
        if self.enable_colregs:
            from neupan_wamv.colregs import ColregsLayer
            self.colregs = ColregsLayer(
                d_safe=self.get_parameter('colregs_d_safe').value,
                t_horizon=self.get_parameter('colregs_t_horizon').value,
                always_give_way=self.get_parameter('colregs_always_give_way').value)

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

        if self.publish_tf:
            self.broadcast_tf(msg)

    def on_world_reset(self):
        """Clear the goal and stop the boat after a Gazebo world reset."""
        self.get_logger().warn('world reset detected: clearing goal, stopping the boat')
        self.goal_received = not self.require_goal
        self.planner.reset()
        self.vision_points_base = None
        self.send_thrust(0.0, 0.0)

    def scan_callback(self, msg: LaserScan):
        self.scan_msg = msg

    def vision_callback(self, msg: PointCloud2):
        pts = pc2.read_points_numpy(msg, field_names=('x', 'y'), skip_nans=True)
        self.vision_points_base = pts.T.astype(np.float64) if pts.shape[0] > 0 else None
        self.vision_stamp = Time.from_msg(msg.header.stamp)

    def target_odom_callback(self, msg: Odometry, topic):
        # target vessel pose is in the world frame; gz twist is body-frame, so
        # rotate it into the world frame to get the world velocity vector
        p = msg.pose.pose.position
        yaw = yaw_from_quaternion(msg.pose.pose.orientation)
        vb = msg.twist.twist.linear
        c, s = math.cos(yaw), math.sin(yaw)
        vx = c * vb.x - s * vb.y
        vy = s * vb.x + c * vb.y
        self.target_vessels[topic] = self._TargetVessel(p.x, p.y, vx, vy, name=topic)

    def goal_callback(self, msg: PoseStamped):
        if self.state is None:
            self.get_logger().warn('goal received but no odometry yet, ignored')
            return

        goal_yaw = yaw_from_quaternion(msg.pose.orientation)
        goal = np.array([[msg.pose.position.x], [msg.pose.position.y], [goal_yaw]])
        start = self.state[0:3].copy()

        self.planner.update_initial_path_from_goal(start, goal)
        self.planner.reset()
        self.goal_received = True
        self.get_logger().info(
            f'new goal: ({goal[0,0]:.1f}, {goal[1,0]:.1f}, {goal_yaw:.2f}), path updated')
        self.publish_initial_path()

    # ---------------- control loop ----------------

    def control_loop(self):
        if self.state is None or not self.goal_received:
            return

        points = None
        if self.scan_msg is not None:
            points = self.scan_to_points(self.scan_msg)

        # fuse the camera IPM obstacle points into the lidar cloud:
        # both are expressed in the world (map) frame before entering the planner
        vision_points = self.fresh_vision_points_world()
        if vision_points is not None:
            points = vision_points if points is None else np.hstack([points, vision_points])

        # COLREGs: append rule-shaped virtual obstacle points (with velocity) for
        # target vessels. Static cloud (lidar+vision) gets zero velocity so the
        # combined velocities array stays aligned with the combined points.
        velocities = None
        self._colregs_points = None
        if self.colregs is not None and self.target_vessels:
            cp, cv, infos = self.colregs.virtual_points(
                self.state, list(self.target_vessels.values()))
            for name, situation, role in infos:
                if situation != 'no_risk':
                    self.get_logger().info(
                        f'COLREGs: {name} -> {situation} ({role})',
                        throttle_duration_sec=1.0)
            if cp is not None:
                # protect COLREGs points from NeuPAN's down-sampling: decimate
                # only the sensor cloud so the keep-clear ring is never thinned
                budget = self.planner.pan.dune_max_num - cp.shape[1]
                if points is not None and points.shape[1] > budget > 0:
                    from neupan.util import downsample_decimation
                    points = downsample_decimation(points, budget)
                n_static = 0 if points is None else points.shape[1]
                static_vel = np.zeros((2, n_static))
                points = cp if points is None else np.hstack([points, cp])
                velocities = np.hstack([static_vel, cv])
                self._colregs_points = cp

        try:
            action, info = self.planner(self.state.copy(), points, velocities)
        except Exception as e:
            self.get_logger().error(f'planner failed: {e}, sending zero thrust')
            self.send_thrust(0.0, 0.0)
            return

        if info['arrive']:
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

    def fresh_vision_points_world(self):
        """Return (2, N) vision obstacle points in the world frame, or None.

        Points arrive in the base frame from the vision detector; they are
        transformed with the current pose and dropped once older than
        vision_timeout (stale detections must not haunt the planner).
        """
        if not self.enable_vision_fusion or self.vision_points_base is None:
            return None

        age = (self.get_clock().now() - self.vision_stamp).nanoseconds * 1e-9
        if age > self.vision_timeout:
            return None

        x, y, psi = self.state[0, 0], self.state[1, 0], self.state[2, 0]
        R = np.array([[math.cos(psi), -math.sin(psi)],
                      [math.sin(psi), math.cos(psi)]])
        return R @ self.vision_points_base + np.array([[x], [y]])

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
        try:
            self.left_pub.publish(Float64(data=float(left)))
            self.right_pub.publish(Float64(data=float(right)))
        except rclpy.exceptions.InvalidHandle:
            pass  # node is shutting down
        except Exception as e:  # rcl context invalid during ctrl-c
            if 'context is invalid' not in str(e):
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
