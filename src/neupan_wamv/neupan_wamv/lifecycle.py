"""Keep the ROS context alive until final zero commands have been sent."""
import signal

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.signals import SignalHandlerOptions


def run_stoppable_node(factory, args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    previous = {}
    node = None
    interrupted = False

    def interrupt(_signum, _frame):
        # Raising through a pybind11 take_message call can corrupt its return
        # conversion. Let the bounded spin finish, then stop with a live context.
        nonlocal interrupted
        interrupted = True

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, interrupt)
        node = factory()
        while rclpy.ok() and not interrupted:
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # Ignore repeated termination requests only during the short drain.
        for signum in previous:
            signal.signal(signum, signal.SIG_IGN)
        try:
            if node is not None:
                if rclpy.ok():
                    for _ in range(3):
                        node.stop()
                        rclpy.spin_once(node, timeout_sec=0.05)
                node.destroy_node()
        finally:
            if rclpy.ok():
                rclpy.shutdown()
            for signum, handler in previous.items():
                signal.signal(signum, handler)
