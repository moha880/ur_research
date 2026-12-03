"""Send a multi-waypoint joint trajectory to a UR arm.

Waypoints come from ROS parameters (see config/waypoints.yaml), so you can
change the motion without editing code.
"""
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectoryPoint

DEFAULT_JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]
# Used only if no YAML file is loaded: a single safe "home" pose after 4 s.
DEFAULT_POSITIONS = [0.0, -1.57, 1.57, -1.57, -1.57, 0.0]
DEFAULT_TIMES = [4.0]


def to_duration(seconds: float) -> Duration:
    return Duration(sec=int(seconds), nanosec=int((seconds - int(seconds)) * 1e9))


class TrajectorySender(Node):
    def __init__(self):
        super().__init__("ur_trajectory_sender")
        self.declare_parameter("controller", "joint_trajectory_controller")
        self.declare_parameter("joint_names", DEFAULT_JOINT_NAMES)
        self.declare_parameter("positions", DEFAULT_POSITIONS)
        self.declare_parameter("times", DEFAULT_TIMES)

        controller = self.get_parameter("controller").value
        action_name = f"/{controller}/follow_joint_trajectory"
        self.get_logger().info(f"Using action server: {action_name}")
        self._client = ActionClient(self, FollowJointTrajectory, action_name)

    def build_goal(self):
        """Build the trajectory goal from parameters. Returns None if they are invalid."""
        joint_names = list(self.get_parameter("joint_names").value)
        positions = list(self.get_parameter("positions").value)
        times = list(self.get_parameter("times").value)
        n_joints = len(joint_names)

        if not times:
            self.get_logger().error("'times' is empty: define at least one waypoint.")
            return None
        if len(positions) != n_joints * len(times):
            self.get_logger().error(
                f"'positions' has {len(positions)} values, but {len(times)} waypoints x "
                f"{n_joints} joints needs {n_joints * len(times)}."
            )
            return None
        if any(t <= 0.0 for t in times) or any(b <= a for a, b in zip(times, times[1:])):
            self.get_logger().error("'times' must be positive and strictly increasing.")
            return None

        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = joint_names
        for i, t in enumerate(times):
            point = JointTrajectoryPoint()
            point.positions = positions[i * n_joints:(i + 1) * n_joints]
            point.time_from_start = to_duration(t)
            goal.trajectory.points.append(point)
        self.get_logger().info(f"Trajectory: {len(times)} waypoints over {times[-1]:.1f} s")
        return goal

    def send(self) -> bool:
        goal = self.build_goal()
        if goal is None:
            return False

        if not self._client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error(
                "Action server not found. Is the driver running, and is this controller "
                "active? Check with: ros2 control list_controllers"
            )
            return False

        send_future = self._client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future)
        handle = send_future.result()
        if not handle.accepted:
            self.get_logger().error("Goal was rejected by the controller.")
            return False
        self.get_logger().info("Goal accepted, executing trajectory...")

        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        result = result_future.result().result
        if result.error_code == FollowJointTrajectory.Result.SUCCESSFUL:
            self.get_logger().info("Trajectory finished successfully.")
            return True
        self.get_logger().error(
            f"Trajectory failed (error_code={result.error_code}): {result.error_string}"
        )
        return False


def main(args=None):
    rclpy.init(args=args)
    node = TrajectorySender()
    try:
        node.send()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
