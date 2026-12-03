"""Transport delay relay node for simulating real in-flight ROS 2 communication latency.

Buffers JointState messages on `in_topic` and republishes them on `out_topic`
after `delay_s` seconds on the node clock (supports use_sim_time:=true).
"""
import collections

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState


class TransportDelayRelay(Node):
    def __init__(self):
        super().__init__("delay_relay")
        p = self.declare_parameter
        self.in_topic = p("in_topic", "/robot_joint_commands_raw").value
        self.out_topic = p("out_topic", "/robot_joint_commands").value
        self.delay_s = float(p("delay_s", 0.0).value)

        self._queue = collections.deque()  # (release_ns, JointState)
        self._pub = self.create_publisher(JointState, self.out_topic, 10)
        self._sub = self.create_subscription(JointState, self.in_topic, self._on_msg, 10)
        self._timer = self.create_timer(0.005, self._flush)
        self.get_logger().info(
            f"TransportDelayRelay: {self.in_topic} -> {self.out_topic} (delay={self.delay_s:.3f} s)"
        )

    def _on_msg(self, msg: JointState):
        if self.delay_s <= 0.0:
            self._pub.publish(msg)
            return
        release_ns = self.get_clock().now().nanoseconds + int(self.delay_s * 1e9)
        self._queue.append((release_ns, msg))

    def _flush(self):
        if not self._queue:
            return
        now_ns = self.get_clock().now().nanoseconds
        while self._queue and self._queue[0][0] <= now_ns:
            _, msg = self._queue.popleft()
            self._pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = TransportDelayRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
