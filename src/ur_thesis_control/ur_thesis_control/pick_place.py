"""Autonomous pick-and-place with MoveIt 2 for a robot simulated in Isaac Sim (xArm 6, or the Franka).

Sequence: find the block on /tf -> move above it -> descend -> grasp -> lift
-> move above the place spot -> descend -> release -> retreat.

Free-space moves are planned by MoveIt (/move_action). Short vertical moves use
straight-line Cartesian paths (/compute_cartesian_path + /execute_trajectory).
All tunable values are ROS parameters (see config/pick_place_<robot>.yaml).
Works with the Franka (GripperCommand gripper) and the xArm 6 (trajectory-controlled gripper).
"""
import math
import threading
import time

import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory, GripperCommand
from geometry_msgs.msg import Pose, Quaternion
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (
    CollisionObject,
    Constraints,
    JointConstraint,
    MoveItErrorCodes,
    OrientationConstraint,
    PlanningScene,
    PositionConstraint,
)
from moveit_msgs.srv import ApplyPlanningScene, GetCartesianPath
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from tf2_ros import Buffer, TransformException, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint


def top_down_quaternion(yaw: float) -> Quaternion:
    """Hand pointing straight down (z-axis toward the table), rotated by yaw about the vertical."""
    return Quaternion(x=math.cos(yaw / 2.0), y=math.sin(yaw / 2.0), z=0.0, w=0.0)


def yaw_from_quaternion(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def to_duration(seconds: float) -> Duration:
    seconds = max(0.0, float(seconds))
    sec = int(seconds)
    nanosec = int(round((seconds - sec) * 1e9))
    if nanosec >= 1_000_000_000:
        sec += 1
        nanosec -= 1_000_000_000
    return Duration(sec=sec, nanosec=nanosec)


def to_seconds(d: Duration) -> float:
    return d.sec + d.nanosec * 1e-9


class PickPlace(Node):
    def __init__(self, node_name: str = "pick_place"):
        super().__init__(node_name)
        p = self.declare_parameter
        # Frames and MoveIt names
        self.base_frame = p("base_frame", "panda_link0").value
        self.object_frame = p("object_frame", "target_cube").value
        self.arm_group = p("arm_group", "panda_arm").value
        self.ee_link = p("ee_link", "panda_hand").value
        # Geometry (metres)
        self.tcp_offset = p("tcp_offset", 0.1034).value  # ee_link origin -> point between fingertips
        self.object_size = p("object_size", 0.04).value
        self.approach_height = p("approach_height", 0.15).value
        self.grasp_z_offset = p("grasp_z_offset", 0.0).value  # raise if fingers touch the table
        self.place_x = p("place_x", 0.35).value
        self.place_y = p("place_y", 0.35).value
        self.place_clearance = p("place_clearance", 0.01).value  # release slightly above the table
        # Table collision box for MoveIt, in the base frame
        self.table_top_z = p("table_top_z", 0.012).value
        self.table_x_min = p("table_x_min", 0.15).value
        self.table_x_max = p("table_x_max", 1.40).value
        self.table_half_width = p("table_half_width", 1.0).value
        # Speed & communication delay perturbation
        self.velocity_scaling = p("velocity_scaling", 0.3).value
        self.cartesian_speed_scaling = p("cartesian_speed_scaling", 0.25).value
        self.command_delay_s = p("command_delay_s", 0.0).value
        # Gripper: "gripper_command" (Franka) or "joint_trajectory" (xArm)
        self.gripper_type = p("gripper_type", "gripper_command").value
        self.gripper_action = p("gripper_action", "/panda_hand_controller/gripper_cmd").value
        self.gripper_joint = p("gripper_joint", "panda_finger_joint1").value  # commanded/checked joint
        self.gripper_open = p("gripper_open", 0.04).value
        self.gripper_closed = p("gripper_closed", 0.0).value
        self.gripper_effort = p("gripper_effort", 40.0).value  # gripper_command only
        self.gripper_move_time = p("gripper_move_time", 1.5).value  # joint_trajectory only
        # If the gripper joint ends this close to fully closed, the fingers caught nothing
        self.grasp_miss_tolerance = p("grasp_miss_tolerance", 0.005).value
        # Closed-loop adaptive recovery (individual ablation flags + all-on preset)
        self.adaptive_recovery = p("adaptive_recovery", False).value
        self.enable_filtering = p("enable_filtering", False).value or self.adaptive_recovery
        self.enable_grasp_check = p("enable_grasp_check", False).value or self.adaptive_recovery
        self.enable_retries = p("enable_retries", False).value or self.adaptive_recovery
        self.enable_slip_check = p("enable_slip_check", False).value or self.adaptive_recovery
        self.max_grasp_retries = p("max_grasp_retries", 6).value
        self.perception_samples = p("perception_samples", 4).value
        self.retry_search_step = p("retry_search_step", 0.015).value
        # Retry search strategy: "reobserve", "fixed", "expanding", "contact_informed" or "contact_rotate"
        self.retry_strategy = p("retry_strategy", "contact_informed").value
        self.finger_half_span = p("finger_half_span", 0.04).value
        # Encoder-based proprioceptive contact/force sensing
        self.enable_encoder_force = p("enable_encoder_force", False).value
        self.contact_z_threshold = p("contact_z_threshold", 0.006).value  # m above commanded grasp_z

        self.move_client = ActionClient(self, MoveGroup, "/move_action")
        self.exec_client = ActionClient(self, ExecuteTrajectory, "/execute_trajectory")
        gripper_action_type = FollowJointTrajectory if self.gripper_type == "joint_trajectory" else GripperCommand
        self.gripper_client = ActionClient(self, gripper_action_type, self.gripper_action)
        self.cartesian_client = self.create_client(GetCartesianPath, "/compute_cartesian_path")
        self.scene_client = self.create_client(ApplyPlanningScene, "/apply_planning_scene")

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.joints = {}
        self.joint_velocities = {}
        self.joint_efforts = {}
        self.create_subscription(JointState, "/joint_states", self._on_joint_states, 10)

    # ---------- small helpers ----------
    def _on_joint_states(self, msg: JointState):
        self.joints.update(zip(msg.name, msg.position))
        if msg.velocity:
            self.joint_velocities.update(zip(msg.name, msg.velocity))
        if msg.effort:
            self.joint_efforts.update(zip(msg.name, msg.effort))

    def encoder_tcp_z(self):
        """Return current TCP Z (metres) in base_frame computed from joint encoders via TF, or None.
        TF gives ee_link; subtract tcp_offset so this is comparable with the commanded grasp_z
        (0 for the xArm, whose ee_link is already the TCP)."""
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, self.ee_link, Time())
            return tf.transform.translation.z - self.tcp_offset
        except TransformException:
            return None

    def arm_effort_norm(self) -> float:
        """Return L2 norm of arm joint efforts from /joint_states (0.0 if unavailable)."""
        arm_effs = [v for k, v in self.joint_efforts.items() if k.startswith("joint")]
        return math.sqrt(sum(e * e for e in arm_effs)) if arm_effs else 0.0

    @staticmethod
    def _wait(future, timeout: float):
        """Block until a future completes (callbacks run on the executor thread)."""
        deadline = time.monotonic() + timeout
        while not future.done():
            if time.monotonic() > deadline:
                return None
            time.sleep(0.01)
        return future.result()

    def sleep_sim(self, seconds: float):
        """Sleep for `seconds` on the node's clock (sim time when use_sim_time is True)."""
        if seconds <= 0.0:
            return
        start_sim = self.get_clock().now().nanoseconds * 1e-9
        # Fallback wall-clock cap prevents hanging if /clock is paused or unavailable.
        wall_deadline = time.monotonic() + max(seconds * 5.0, seconds + 5.0)
        while time.monotonic() < wall_deadline:
            now_sim = self.get_clock().now().nanoseconds * 1e-9
            if now_sim - start_sim >= seconds:
                return
            time.sleep(0.02)

    def _hand_pose(self, x: float, y: float, tcp_z: float, yaw: float) -> Pose:
        """Pose of ee_link that puts the point between the fingertips at (x, y, tcp_z)."""
        pose = Pose()
        pose.position.x, pose.position.y = x, y
        pose.position.z = tcp_z + self.tcp_offset
        pose.orientation = top_down_quaternion(yaw)
        return pose

    def gripper_position(self) -> float:
        return self.joints.get(self.gripper_joint, self.gripper_open)

    # ---------- setup ----------
    def wait_for_interfaces(self) -> bool:
        log = self.get_logger()
        checks = [
            ("/move_action", lambda: self.move_client.wait_for_server(timeout_sec=10.0)),
            ("/execute_trajectory", lambda: self.exec_client.wait_for_server(timeout_sec=10.0)),
            (self.gripper_action, lambda: self.gripper_client.wait_for_server(timeout_sec=10.0)),
            ("/compute_cartesian_path", lambda: self.cartesian_client.wait_for_service(timeout_sec=10.0)),
            ("/apply_planning_scene", lambda: self.scene_client.wait_for_service(timeout_sec=10.0)),
        ]
        for name, check in checks:
            if not check():
                log.error(f"{name} not available. Is the MoveIt launch running?")
                return False
        deadline = time.monotonic() + 10.0
        while self.gripper_joint not in self.joints:
            if time.monotonic() > deadline:
                log.error(f"No '{self.gripper_joint}' on /joint_states. Is Isaac Sim playing?")
                return False
            time.sleep(0.1)
        log.info("Connected to MoveIt, the gripper and joint states.")
        return True

    def add_table(self) -> bool:
        """Tell MoveIt about the table in front of the robot so plans stay above it."""
        x_min, x_max, half_width = self.table_x_min, self.table_x_max, self.table_half_width
        bottom = self.table_top_z - 0.20
        table = CollisionObject()
        table.header.frame_id = self.base_frame
        table.id = "table"
        table.operation = CollisionObject.ADD
        box = SolidPrimitive(type=SolidPrimitive.BOX)
        box.dimensions = [x_max - x_min, 2 * half_width, self.table_top_z - bottom]
        pose = Pose()
        pose.position.x = (x_min + x_max) / 2.0
        pose.position.z = (self.table_top_z + bottom) / 2.0
        table.primitives.append(box)
        table.primitive_poses.append(pose)

        scene = PlanningScene(is_diff=True)
        scene.world.collision_objects.append(table)
        response = self._wait(self.scene_client.call_async(ApplyPlanningScene.Request(scene=scene)), 10.0)
        if response is None or not response.success:
            self.get_logger().error("Could not add the table to the planning scene.")
            return False
        return True

    # ---------- perception ----------
    def find_object(self, timeout: float = 5.0):
        """Return (x, y, z, yaw) of the object in the base frame, or None."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                tf = self.tf_buffer.lookup_transform(self.base_frame, self.object_frame, Time())
                t, q = tf.transform.translation, tf.transform.rotation
                return t.x, t.y, t.z, yaw_from_quaternion(q)
            except TransformException:
                time.sleep(0.1)
        self.get_logger().error(
            f"No transform {self.base_frame} -> {self.object_frame}. Is the Isaac Sim scene loaded and playing?"
        )
        return None

    # ---------- motion ----------
    def move_to(self, pose: Pose, label: str, attempts: int = 2) -> bool:
        """Plan and execute a free-space move of ee_link to pose."""
        goal = MoveGroup.Goal()
        req = goal.request
        req.group_name = self.arm_group
        req.num_planning_attempts = 5
        req.allowed_planning_time = 5.0
        req.max_velocity_scaling_factor = self.velocity_scaling
        req.max_acceleration_scaling_factor = self.velocity_scaling
        req.start_state.is_diff = True

        position = PositionConstraint()
        position.header.frame_id = self.base_frame
        position.link_name = self.ee_link
        position.constraint_region.primitives.append(SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[0.005]))
        region_pose = Pose()
        region_pose.position = pose.position
        position.constraint_region.primitive_poses.append(region_pose)
        position.weight = 1.0

        orientation = OrientationConstraint()
        orientation.header.frame_id = self.base_frame
        orientation.link_name = self.ee_link
        orientation.orientation = pose.orientation
        orientation.absolute_x_axis_tolerance = 0.02
        orientation.absolute_y_axis_tolerance = 0.02
        orientation.absolute_z_axis_tolerance = 0.02
        orientation.weight = 1.0

        req.goal_constraints.append(Constraints(position_constraints=[position], orientation_constraints=[orientation]))
        return self._send_move_group(goal, label, attempts)

    def move_to_joints(self, names, positions, label: str, attempts: int = 2) -> bool:
        """Plan and execute a move to the given joint angles (radians)."""
        goal = MoveGroup.Goal()
        req = goal.request
        req.group_name = self.arm_group
        req.num_planning_attempts = 5
        req.allowed_planning_time = 5.0
        req.max_velocity_scaling_factor = self.velocity_scaling
        req.max_acceleration_scaling_factor = self.velocity_scaling
        req.start_state.is_diff = True
        joints = [
            JointConstraint(joint_name=n, position=float(q), tolerance_above=0.01, tolerance_below=0.01, weight=1.0)
            for n, q in zip(names, positions)
        ]
        req.goal_constraints.append(Constraints(joint_constraints=joints))
        return self._send_move_group(goal, label, attempts)

    def _send_move_group(self, goal, label: str, attempts: int) -> bool:
        if self.command_delay_s > 0.0:
            self.sleep_sim(self.command_delay_s)
        goal.planning_options.plan_only = False
        for attempt in range(1, attempts + 1):
            self.get_logger().info(f"{label} (attempt {attempt})")
            handle = self._wait(self.move_client.send_goal_async(goal), 10.0)
            if handle is None or not handle.accepted:
                self.get_logger().warn("MoveIt rejected the goal.")
                continue
            result = self._wait(handle.get_result_async(), 60.0)
            if result is not None and result.result.error_code.val == MoveItErrorCodes.SUCCESS:
                return True
            code = None if result is None else result.result.error_code.val
            self.get_logger().warn(f"{label} failed (MoveIt error code {code}).")
        return False

    def move_linear(self, pose: Pose, label: str) -> bool:
        """Straight-line move of ee_link to pose, slowed down for safety."""
        self.get_logger().info(label)
        if self.command_delay_s > 0.0:
            self.sleep_sim(self.command_delay_s)
        req = GetCartesianPath.Request()
        req.header.frame_id = self.base_frame
        req.start_state.is_diff = True
        req.group_name = self.arm_group
        req.link_name = self.ee_link
        req.waypoints = [pose]
        req.max_step = 0.005
        req.jump_threshold = 0.0
        req.avoid_collisions = True
        response = self._wait(self.cartesian_client.call_async(req), 10.0)
        if response is None or response.fraction < 0.95:
            fraction = None if response is None else round(response.fraction, 2)
            self.get_logger().error(f"{label}: no straight-line path (fraction {fraction}).")
            return False

        trajectory = response.solution
        points = trajectory.joint_trajectory.points
        slow = 1.0 / max(self.cartesian_speed_scaling, 0.01)
        if points and to_seconds(points[-1].time_from_start) > 0.0:
            for pt in points:
                pt.time_from_start = to_duration(to_seconds(pt.time_from_start) * slow)
                pt.velocities = [v / slow for v in pt.velocities]
                pt.accelerations = [a / (slow * slow) for a in pt.accelerations]
        else:  # no timing from MoveIt: spread points evenly
            for i, pt in enumerate(points):
                pt.time_from_start = to_duration(0.05 * slow * i)
                pt.velocities, pt.accelerations = [], []

        goal = ExecuteTrajectory.Goal(trajectory=trajectory)
        handle = self._wait(self.exec_client.send_goal_async(goal), 10.0)
        if handle is None or not handle.accepted:
            self.get_logger().error(f"{label}: execution goal rejected.")
            return False
        result = self._wait(handle.get_result_async(), 60.0)
        if result is None or result.result.error_code.val != MoveItErrorCodes.SUCCESS:
            code = None if result is None else result.result.error_code.val
            self.get_logger().error(f"{label}: execution failed (MoveIt error code {code}).")
            return False
        return True

    def gripper(self, position: float, label: str):
        """Command the fingers. Closing on an object may end 'stalled' or short of the target; that's fine."""
        self.get_logger().info(label)
        if self.command_delay_s > 0.0:
            self.sleep_sim(self.command_delay_s)
        if self.gripper_type == "joint_trajectory":
            goal = FollowJointTrajectory.Goal()
            goal.trajectory.joint_names = [self.gripper_joint]
            # Include explicit start (current pos, t=0) and end (target, t=move_time) points.
            # With open_loop_control the JTC ignores velocity state, but providing both endpoints
            # prevents undefined interpolation and ensures the target reaches the hardware.
            current = self.gripper_position()
            start_pt = JointTrajectoryPoint(
                positions=[float(current)], velocities=[0.0], time_from_start=to_duration(0.0)
            )
            end_pt = JointTrajectoryPoint(
                positions=[float(position)], velocities=[0.0],
                time_from_start=to_duration(self.gripper_move_time)
            )
            goal.trajectory.points.extend([start_pt, end_pt])
            timeout = self.gripper_move_time + 5.0
        else:
            goal = GripperCommand.Goal()
            goal.command.position = float(position)
            goal.command.max_effort = float(self.gripper_effort)
            timeout = 5.0
        handle = self._wait(self.gripper_client.send_goal_async(goal), 5.0)
        if handle is not None and handle.accepted:
            self._wait(handle.get_result_async(), timeout)
        self.sleep_sim(1.0)  # let the fingers settle in the simulation

    # ---------- the task ----------
    def prepare(self) -> bool:
        """Connect to MoveIt, the gripper and joint states, and add the table to the planning scene."""
        return self.wait_for_interfaces() and self.add_table()

    def _is_holding_object(self) -> bool:
        """Check gripper joint sensor to verify an object is actually held (not empty or jammed open)."""
        grip = self.gripper_position()
        missed_closed = abs(grip - self.gripper_closed) < self.grasp_miss_tolerance
        if self.gripper_type == "joint_trajectory":
            jammed_open = abs(grip - self.gripper_open) < 0.10
            return (not missed_closed) and (not jammed_open)
        return not missed_closed

    def _filtered_observe(self, re_observe_fn, fallback):
        """Average multiple noisy sensor readings to reduce perception variance."""
        if re_observe_fn is None:
            return fallback
        samples = []
        for _ in range(max(1, self.perception_samples)):
            obs = re_observe_fn()
            if obs is not None:
                samples.append(obs)
            self.sleep_sim(0.05)
        if not samples:
            return fallback
        n = len(samples)
        mx = sum(s[0] for s in samples) / n
        my = sum(s[1] for s in samples) / n
        mz = sum(s[2] for s in samples) / n
        # Circular mean for yaw
        msin = sum(math.sin(s[3]) for s in samples) / n
        mcos = sum(math.cos(s[3]) for s in samples) / n
        return (mx, my, mz, math.atan2(msin, mcos))

    @staticmethod
    def _expanding_ring_offsets():
        """2 cm -> 4 cm -> 6 cm expanding search offsets around the initial estimate."""
        r1, r2, r3 = 0.02, 0.04, 0.06
        d2 = 0.028  # 4 cm / sqrt(2)
        return [
            (r1, 0.0), (-r1, 0.0), (0.0, r1), (0.0, -r1),
            (r2, 0.0), (-r2, 0.0), (0.0, r2), (0.0, -r2),
            (d2, d2), (-d2, d2), (d2, -d2), (-d2, -d2),
            (r3, 0.0), (-r3, 0.0), (0.0, r3), (0.0, -r3),
        ]

    def pick_and_place(
        self, x: float, y: float, z: float, object_yaw: float,
        re_observe_fn=None, on_grasp_fail_fn=None,
    ):
        """Pick the object believed to be at (x, y, z, yaw) and place it at (place_x, place_y).
        Supports independent ablation flags: enable_filtering, enable_grasp_check,
        enable_retries, and enable_slip_check (or adaptive_recovery=True for all four),
        plus retry_strategy: 'reobserve', 'fixed', 'expanding', 'contact_informed' or 'contact_rotate'.

        contact_rotate = contact_informed plus one extra move. A finger landing on the block only says
        where the block is along the gripper's closing axis. When the fingers instead close on nothing,
        the block is probably off to the side, across that axis, so the next attempt probes the same
        spot again with the gripper turned 90 degrees: the old "across" direction is now the closing
        direction, where a finger can land on the block and trigger a contact-informed shift. Each spot
        is probed this way once; after that the expanding-ring search takes over, as in contact_informed.
        After a contact-informed shift, contact_rotate keeps the gripper yaw at which the contact
        happened, so the shift lies along the closing axis, the direction the open gripper tolerates most.

        Returns None on success, otherwise the name of the step that failed."""
        log = self.get_logger()
        self.gripper(self.gripper_open, "Opening gripper")

        base_x, base_y, base_z, base_yaw_obs = x, y, z, object_yaw
        if self.enable_filtering and re_observe_fn is not None:
            rx, ry, rz, ryaw = self._filtered_observe(re_observe_fn, (base_x, base_y, base_z, base_yaw_obs))
            base_x = 0.5 * base_x + 0.5 * rx
            base_y = 0.5 * base_y + 0.5 * ry
            base_z, base_yaw_obs = rz, ryaw

        max_attempts = (self.max_grasp_retries + 1) if self.enable_retries else 1
        s = self.retry_search_step
        fixed_offsets = [(s, 0.0), (-s, 0.0), (0.0, s), (0.0, -s)]
        expanding_offsets = self._expanding_ring_offsets()
        ring_idx = 0
        contact_queue = []  # priority (tx, ty, grasp_yaw) candidates when a finger lands on top of the block
        contact_mode = self.retry_strategy in ("contact_informed", "contact_rotate")
        rotate_mode = self.retry_strategy == "contact_rotate"
        rotate_spot = None    # contact_rotate: spot to probe again with the gripper turned 90 degrees
        probed_spots = set()  # contact_rotate: spots already probed in both orientations

        cur_x, cur_y, cur_z, cur_yaw = base_x, base_y, base_z, base_yaw_obs
        grasp_yaw = None
        prev_grasp_yaw = None
        orig_cart_scale = self.cartesian_speed_scaling
        self.last_grasp_attempts = 0
        self.last_contact_events = 0  # times a finger landed on the block (drive_joint stayed near open)
        self.last_rotate_probes = 0   # contact_rotate: 90-degree probes made

        try:
            for attempt in range(max_attempts):
                self.last_grasp_attempts = attempt + 1
                yaw_hint = None  # contact_rotate: preferred gripper yaw for this attempt
                if attempt > 0:
                    self.cartesian_speed_scaling = max(0.10, orig_cart_scale * 0.65)
                    if self.retry_strategy == "reobserve":
                        if re_observe_fn is not None:
                            obs = (
                                self._filtered_observe(re_observe_fn, (cur_x, cur_y, cur_z, cur_yaw))
                                if self.enable_filtering else re_observe_fn()
                            )
                            if obs is not None:
                                cur_x, cur_y, cur_z, cur_yaw = obs
                        log.info(f"[Adaptive:reobserve] Retry {attempt}/{max_attempts - 1}: ({cur_x:.3f}, {cur_y:.3f})")
                    elif self.retry_strategy == "fixed":
                        dx_loc, dy_loc = fixed_offsets[(attempt - 1) % len(fixed_offsets)]
                        cur_x, cur_y = base_x + dx_loc, base_y + dy_loc
                        log.info(f"[Adaptive:fixed] Retry {attempt}/{max_attempts - 1}: offset=({dx_loc:+.3f}, {dy_loc:+.3f})")
                    elif contact_mode and contact_queue:
                        cur_x, cur_y, contact_yaw = contact_queue.pop(0)
                        if rotate_mode:
                            yaw_hint = contact_yaw
                        log.info(f"[Adaptive:contact] Retry {attempt}/{max_attempts - 1}: shifting to ({cur_x:.3f}, {cur_y:.3f})")
                    elif rotate_mode and rotate_spot is not None and prev_grasp_yaw is not None:
                        cur_x, cur_y = rotate_spot
                        rotate_spot = None
                        yaw_hint = "rotate"
                        self.last_rotate_probes += 1
                        log.info(f"[Adaptive:rotate] Retry {attempt}/{max_attempts - 1}: same spot ({cur_x:.3f}, {cur_y:.3f}), gripper turned 90 deg")
                    else:
                        # "expanding" or "contact_informed" fallback after 0.850 empty miss
                        dx_loc, dy_loc = expanding_offsets[ring_idx % len(expanding_offsets)]
                        ring_idx += 1
                        cur_x, cur_y = base_x + dx_loc, base_y + dy_loc
                        log.info(f"[Adaptive:expanding] Retry {attempt}/{max_attempts - 1}: offset=({dx_loc:+.3f}, {dy_loc:+.3f})")

                base_yaw = math.remainder(cur_yaw, math.pi / 2.0)
                yaw_candidates = [base_yaw, base_yaw + math.pi / 2.0, base_yaw - math.pi / 2.0]
                if yaw_hint == "rotate":
                    # Both of these put the closing axis at 90 degrees to the last attempt's; if neither is
                    # reachable, fall back to the usual yaws rather than giving up on the trial.
                    yaw_candidates = [prev_grasp_yaw + math.pi / 2.0, prev_grasp_yaw - math.pi / 2.0] + yaw_candidates
                elif yaw_hint is not None:
                    yaw_candidates = [yaw_hint] + yaw_candidates
                unique = []
                for yaw in yaw_candidates:  # drop repeats (same hand pose), keep the order
                    if all(abs(math.remainder(yaw - u, 2.0 * math.pi)) > 1e-3 for u in unique):
                        unique.append(yaw)
                yaw_candidates = unique
                grasp_yaw = None
                for yaw in yaw_candidates:
                    if self.move_to(
                        self._hand_pose(cur_x, cur_y, cur_z + self.approach_height, yaw),
                        "Moving above the block",
                        attempts=1,
                    ):
                        grasp_yaw = yaw
                        break
                if grasp_yaw is None:
                    log.error("Could not reach a pose above the block.")
                    return "approach"
                if yaw_hint == "rotate" and abs(math.remainder(grasp_yaw - prev_grasp_yaw, math.pi)) < 1e-3:
                    log.warn("[Adaptive:rotate] The turned gripper pose was unreachable; probing with the previous yaw.")
                prev_grasp_yaw = grasp_yaw

                grasp_z = cur_z + self.grasp_z_offset
                if not self.move_linear(self._hand_pose(cur_x, cur_y, grasp_z, grasp_yaw), "Descending to the block"):
                    return "descend"

                # Proprioceptive encoder contact check: if arm encoders stalled above grasp_z, a finger hit the block
                tcp_z = self.encoder_tcp_z()
                z_res = (tcp_z - grasp_z) if tcp_z is not None else 0.0
                if (
                    self.enable_encoder_force
                    and z_res > self.contact_z_threshold
                    and attempt < max_attempts - 1
                ):
                    eff = self.arm_effort_norm()
                    log.warn(
                        f"[EncoderForce] Contact detected via arm encoders "
                        f"(z_residual={z_res * 1000.0:.1f} mm, effort={eff:.2f}); shifting along closing axis."
                    )
                    if contact_mode:
                        cy_x, cy_y = math.sin(grasp_yaw), -math.cos(grasp_yaw)
                        span = self.finger_half_span
                        self.last_contact_events += 1
                        contact_queue = [
                            (cur_x + span * cy_x, cur_y + span * cy_y, grasp_yaw),
                            (cur_x - span * cy_x, cur_y - span * cy_y, grasp_yaw),
                        ] + contact_queue
                    self.move_linear(
                        self._hand_pose(cur_x, cur_y, cur_z + self.approach_height, grasp_yaw),
                        "Lifting after encoder contact",
                    )
                    continue

                self.gripper(self.gripper_closed, "Closing gripper")
                grip = self.gripper_position()
                holding = (
                    self._is_holding_object()
                    if self.enable_grasp_check
                    else abs(grip - self.gripper_closed) >= self.grasp_miss_tolerance
                )
                if not holding:
                    if on_grasp_fail_fn is not None:
                        on_grasp_fail_fn(attempt, grip)
                    if attempt < max_attempts - 1:
                        # Contact-informed logic: 0.000 means a finger hit top of block -> shift +/- half_span along closing axis
                        if (
                            contact_mode
                            and self.gripper_type == "joint_trajectory"
                            and abs(grip - self.gripper_open) < 0.15
                        ):
                            # Local gripper Y-axis (closing direction) in base_frame under top_down_quaternion(grasp_yaw)
                            cy_x = math.sin(grasp_yaw)
                            cy_y = -math.cos(grasp_yaw)
                            span = self.finger_half_span
                            self.last_contact_events += 1
                            contact_queue = [
                                (cur_x + span * cy_x, cur_y + span * cy_y, grasp_yaw),
                                (cur_x - span * cy_x, cur_y - span * cy_y, grasp_yaw),
                            ] + contact_queue
                            log.warn(f"[Adaptive:contact] Finger hit block top ({grip:.3f}); queued closing-axis shifts.")
                        else:
                            if rotate_mode:
                                spot = (round(cur_x, 3), round(cur_y, 3))
                                if spot not in probed_spots:
                                    probed_spots.add(spot)
                                    rotate_spot = (cur_x, cur_y)
                            log.warn(f"[Adaptive] Grasp check failed ({self.gripper_joint} = {grip:.3f}); recovering.")
                        self.gripper(self.gripper_open, "Opening gripper")
                        self.move_linear(
                            self._hand_pose(cur_x, cur_y, cur_z + self.approach_height, grasp_yaw),
                            "Lifting to re-observe",
                        )
                        continue
                    log.error(f"Grasp missed ({self.gripper_joint} = {grip:.3f}). Opening and stopping.")
                    self.gripper(self.gripper_open, "Opening gripper")
                    return "grasp"

                log.info(f"Holding the block ({self.gripper_joint} = {grip:.3f}, fully closed would be {self.gripper_closed})")
                if not self.move_linear(self._hand_pose(cur_x, cur_y, grasp_z + self.approach_height, grasp_yaw), "Lifting"):
                    return "lift"

                if self.enable_slip_check and not self._is_holding_object():
                    if on_grasp_fail_fn is not None:
                        on_grasp_fail_fn(attempt, self.gripper_position())
                    if attempt < max_attempts - 1:
                        log.warn(f"[Adaptive] Object slipped during lift ({self.gripper_joint} = {self.gripper_position():.3f}); retrying.")
                        self.gripper(self.gripper_open, "Opening gripper")
                        continue
                    log.error("Object slipped during lift.")
                    self.gripper(self.gripper_open, "Opening gripper")
                    return "grasp"
                break
        finally:
            self.cartesian_speed_scaling = orig_cart_scale

        place_z = cur_z + self.place_clearance
        above_place = self._hand_pose(self.place_x, self.place_y, place_z + self.approach_height, grasp_yaw)
        if not self.move_to(above_place, "Moving above the place spot"):
            return "transport"
        if not self.move_linear(self._hand_pose(self.place_x, self.place_y, place_z, grasp_yaw), "Lowering the block"):
            return "lower"

        self.gripper(self.gripper_open, "Releasing")
        if not self.move_linear(above_place, "Retreating"):
            return "retreat"
        return None

    def run(self) -> bool:
        log = self.get_logger()
        if not self.prepare():
            return False
        found = self.find_object()
        if found is None:
            return False
        x, y, z, object_yaw = found
        log.info(f"Block found at x={x:.3f}, y={y:.3f}, z={z:.3f} m, yaw={math.degrees(object_yaw):.0f} deg")
        if self.pick_and_place(x, y, z, object_yaw, re_observe_fn=self.find_object) is not None:
            return False
        found = self.find_object()
        if found is not None:
            log.info(f"Block now at x={found[0]:.3f}, y={found[1]:.3f} (target {self.place_x:.3f}, {self.place_y:.3f})")
        return True


def main(args=None):
    rclpy.init(args=args)
    node = PickPlace()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    try:
        ok = node.run()
        if ok:
            node.get_logger().info("Pick-and-place finished successfully.")
        else:
            node.get_logger().error("Pick-and-place stopped early. See the messages above.")
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
