"""Independent thrust-command expiry, including when simulation time pauses."""
import math
import time

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from geometry_msgs.msg import Vector3Stamped
from std_msgs.msg import Float64

from neupan_wamv.lifecycle import run_stoppable_node
from neupan_wamv.pose_history import stamp_to_ns


class CommandLease:
    def __init__(self, timeout=0.5, max_thrust=250.0, wall_timeout=2.0):
        if not all(math.isfinite(x) and x > 0 for x in (timeout, max_thrust, wall_timeout)):
            raise ValueError('command timeout and thrust limit must be positive')
        self.timeout = timeout
        self.max_thrust = max_thrust
        self.wall_timeout = wall_timeout
        self.clear()

    def clear(self):
        self.thrust = (0.0, 0.0)
        self.stamp_ns = None
        self.received_wall = None

    def update(self, left, right, stamp_ns, sim_ns, wall):
        age = (sim_ns-stamp_ns)*1e-9
        if not all(math.isfinite(v) for v in (left, right)) or not 0 <= age <= self.timeout:
            self.clear()
            return False
        self.thrust = tuple(max(-self.max_thrust, min(self.max_thrust, v)) for v in (left, right))
        self.stamp_ns = stamp_ns
        self.received_wall = wall
        return True

    def output(self, sim_ns, wall):
        if self.stamp_ns is None:
            return (0.0, 0.0)
        if not (0 <= (sim_ns-self.stamp_ns)*1e-9 <= self.timeout
                and 0 <= wall-self.received_wall <= self.wall_timeout):
            self.clear()
        return self.thrust


class ThrustGuard(Node):
    def __init__(self):
        super().__init__('thrust_guard')
        self.declare_parameter('command_topic', '/wamv/thrusters/command')
        self.declare_parameter('applied_topic', '/wamv/thrusters/applied')
        self.declare_parameter('left_topic', '/wamv/thrusters/left/thrust')
        self.declare_parameter('right_topic', '/wamv/thrusters/right/thrust')
        self.declare_parameter('command_timeout', 0.5)
        self.declare_parameter('command_wall_timeout', 2.0)
        self.declare_parameter('max_thrust', 250.0)
        self.lease = CommandLease(self.get_parameter('command_timeout').value,
                                  self.get_parameter('max_thrust').value,
                                  self.get_parameter('command_wall_timeout').value)
        self._stopping = False
        self.left_pub = self.create_publisher(Float64, self.get_parameter('left_topic').value, 1)
        self.right_pub = self.create_publisher(Float64, self.get_parameter('right_topic').value, 1)
        self.applied_pub = self.create_publisher(Vector3Stamped, self.get_parameter('applied_topic').value, 1)
        self.create_subscription(Vector3Stamped, self.get_parameter('command_topic').value,
                                 self.command_callback, 1)
        self._steady_clock = Clock(clock_type=ClockType.STEADY_TIME)
        self.timer = self.create_timer(0.05, self.tick, clock=self._steady_clock)

    def command_callback(self, msg):
        if self._stopping:
            return
        self.lease.update(msg.vector.x, msg.vector.y, stamp_to_ns(msg.header.stamp),
                          self.get_clock().now().nanoseconds, time.monotonic())
        self.tick()

    def tick(self):
        now = self.get_clock().now()
        left, right = self.lease.output(now.nanoseconds, time.monotonic())
        self.left_pub.publish(Float64(data=float(left)))
        self.right_pub.publish(Float64(data=float(right)))
        applied = Vector3Stamped()
        applied.header.stamp = now.to_msg()
        applied.vector.x, applied.vector.y = float(left), float(right)
        self.applied_pub.publish(applied)

    def stop(self):
        self._stopping = True
        self.timer.cancel()
        self.lease.clear()
        self.tick()


def main(args=None):
    run_stoppable_node(ThrustGuard, args)


if __name__ == '__main__':
    main()
