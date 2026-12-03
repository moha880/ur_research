"""Keyboard & gamepad teleoperation via MoveIt Servo, with latency injection and benchmark CSV logging.

Controls (in terminal):
  W / S       : +X / -X (forward / backward)
  A / D       : +Y / -Y (left / right)
  R / F       : +Z / -Z (up / down)
  Q / E       : +Yaw / -Yaw
  Space       : Toggle gripper open / closed
  + / -       : Increase / decrease linear speed
  N           : Start next seeded trial (reset arm + teleport cube)
  Enter       : Finish & score current trial (writes row to CSV)
  X / Ctrl-C  : Quit and print summary
"""
import collections
import csv
import math
import os
import random
import select
import sys
import termios
import threading
import time
import tty
from datetime import datetime

import rclpy
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import TwistStamped
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.time import Time as RclpyTime
from sensor_msgs.msg import Joy
from std_msgs.msg import Int8
from std_srvs.srv import Trigger
from tf2_ros import TransformException
from trajectory_msgs.msg import JointTrajectoryPoint

from ur_thesis_control.adaptive_control import AdaptiveVelocityController
from ur_thesis_control.benchmark import Benchmark, CSV_FIELDS
from ur_thesis_control.pick_place import to_duration, top_down_quaternion, yaw_from_quaternion

KEY_BINDINGS = {
    "w": (1, 0, 0, 0),
    "s": (-1, 0, 0, 0),
    "a": (0, 1, 0, 0),
    "d": (0, -1, 0, 0),
    "r": (0, 0, 1, 0),
    "f": (0, 0, -1, 0),
    "q": (0, 0, 0, 1),
    "e": (0, 0, 0, -1),
}

HELP_TEXT = """
=== xArm 6 3D Position Teleoperation (MoveIt Servo) ===
  W/S : +X/-X    A/D : +Y/-Y    R/F : +Z/-Z    Q/E : +Yaw/-Yaw
  Space : Toggle gripper    +/- : Speed    P : Print 3D pose
  N : New seeded trial    Enter : Score trial    X : Quit
"""


class TeleopBenchmark(Benchmark):
    def __init__(self):
        super().__init__()
        p = self.declare_parameter
        self.linear_speed = p("teleop_linear_speed", 0.20).value
        self.angular_speed = p("teleop_angular_speed", 1.0).value
        self.twist_topic = p("servo_twist_topic", "/servo_server/delta_twist_cmds").value
        self.start_servo_srv = p("start_servo_service", "/servo_server/start_servo").value

        self.twist_pub = self.create_publisher(TwistStamped, self.twist_topic, 10)
        self.servo_start_client = self.create_client(Trigger, self.start_servo_srv)
        self.arm_traj_client = ActionClient(self, FollowJointTrajectory, "/xarm6_traj_controller/follow_joint_trajectory")
        self.create_subscription(Joy, "/joy", self._on_joy, 10)
        self.create_subscription(Int8, "/servo_server/status", self._on_servo_status, 10)
        self._last_servo_status = 0

        self._cmd_queue = collections.deque()  # (release_sim_s, kind, payload)
        self._gripper_closed_state = False
        self._joy_twist = (0.0, 0.0, 0.0, 0.0)
        self._joy_last_gripper_btn = 0

        # 3D target setpoint [x, y, z] & yaw in base_frame + gravity-compensating PI + MRAC
        self._target_xyz = None
        self._target_yaw = 0.0
        self._err_integral = [0.0, 0.0, 0.0]
        self.step_m = p("teleop_step_m", 0.02).value
        self.step_yaw = p("teleop_step_yaw", 0.10).value
        self.pos_kp = p("teleop_pos_kp", 1.6).value
        self.pos_ki = p("teleop_pos_ki", 0.8).value
        self.ori_gain = p("teleop_ori_gain", 0.6).value
        self.z_min = p("teleop_z_min", 0.015).value
        self.z_max = p("teleop_z_max", 0.55).value
        self.x_bounds = (0.15, 0.65)
        self.y_bounds = (-0.45, 0.45)
        self.enable_adaptive = p("enable_adaptive", True).value
        self.adaptive_ctrl = AdaptiveVelocityController(
            tau_ref=p("adaptive_tau_ref", 0.05).value,
            gamma=p("adaptive_gamma", 0.6).value,
            sigma=p("adaptive_sigma", 0.8).value,
            k_fb=p("adaptive_k_fb", 0.25).value,
        )
        self._last_flush_time = time.monotonic()

    def _on_servo_status(self, msg: Int8):
        if msg.data != self._last_servo_status:
            self._last_servo_status = msg.data
            labels = {
                0: "OK",
                1: "DECELERATE_SINGULARITY",
                2: "HALT_SINGULARITY",
                3: "DECELERATE_LEAVING_SINGULARITY",
                4: "DECELERATE_COLLISION",
                5: "HALT_COLLISION",
                6: "JOINT_BOUND",
            }
            label = labels.get(msg.data, f"CODE_{msg.data}")
            if msg.data != 0:
                self.get_logger().warn(f"[Servo Status] {label}")
            else:
                self.get_logger().info("[Servo Status] OK")

    def _on_joy(self, msg: Joy):
        # Standard Xbox/Logitech mapping: left stick (axes 1,0 -> X,Y), right stick Y (axis 4 -> Z), triggers/X
        if len(msg.axes) >= 5:
            deadzone = 0.1
            ax = lambda i: msg.axes[i] if abs(msg.axes[i]) > deadzone else 0.0
            self._joy_twist = (ax(1), ax(0), ax(4), ax(3))
        if len(msg.buttons) >= 1:
            if msg.buttons[0] == 1 and self._joy_last_gripper_btn == 0:
                self.queue_gripper_toggle()
            self._joy_last_gripper_btn = msg.buttons[0]

    def start_servo(self) -> bool:
        if not self.servo_start_client.wait_for_service(timeout_sec=10.0):
            self.get_logger().error(f"{self.start_servo_srv} not available. Launch teleop.launch.py first.")
            return False
        res = self._wait(self.servo_start_client.call_async(Trigger.Request()), 5.0)
        if res is None or not res.success:
            self.get_logger().error("Failed to start MoveIt Servo.")
            return False
        self.get_logger().info("MoveIt Servo started.")
        return True

    def _ee_pose(self):
        """Return (x, y, z, quaternion) of ee_link in base_frame, or None."""
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, self.ee_link, RclpyTime())
            t = tf.transform.translation
            q = tf.transform.rotation
            return (t.x, t.y, t.z, q)
        except TransformException:
            return None

    def sync_target_to_ee(self) -> bool:
        """Initialize or reset 3D target position & yaw to the current end-effector pose."""
        pose = self._ee_pose()
        if pose is None:
            return False
        x, y, z, q = pose
        self._target_xyz = [
            max(self.x_bounds[0], min(self.x_bounds[1], x)),
            max(self.y_bounds[0], min(self.y_bounds[1], y)),
            max(self.z_min, min(self.z_max, z)),
        ]
        self._target_yaw = yaw_from_quaternion(q)
        self._err_integral = [0.0, 0.0, 0.0]
        return True

    def _orientation_hold_twist(self, q_cur, target_yaw: float):
        """Compute angular velocity (wx, wy, wz) in base_frame to hold top-down orientation at target_yaw."""
        q_tgt = top_down_quaternion(target_yaw)
        # q_err = q_tgt * conj(q_cur)
        cx, cy, cz, cw = -q_cur.x, -q_cur.y, -q_cur.z, q_cur.w
        ex = q_tgt.w * cx + q_tgt.x * cw + q_tgt.y * cz - q_tgt.z * cy
        ey = q_tgt.w * cy - q_tgt.x * cz + q_tgt.y * cw + q_tgt.z * cx
        ez = q_tgt.w * cz + q_tgt.x * cy - q_tgt.y * cx + q_tgt.z * cw
        ew = q_tgt.w * cw - q_tgt.x * cx - q_tgt.y * cy - q_tgt.z * cz
        if ew < 0.0:
            ex, ey, ez, ew = -ex, -ey, -ez, -ew
        v_norm = math.sqrt(ex * ex + ey * ey + ez * ez)
        if v_norm < 0.020:
            return (0.0, 0.0, 0.0)
        angle = 2.0 * math.atan2(v_norm, ew)
        eff_angle = max(0.0, angle - 0.040)
        scale = min(self.angular_speed, self.ori_gain * eff_angle) / v_norm
        return (ex * scale, ey * scale, ez * scale)

    def queue_twist(self, vx: float, vy: float, vz: float, wz: float):
        release = self.sim_seconds() + self.command_delay_s
        self._cmd_queue.append((release, "twist", (vx, vy, vz, wz)))

    def queue_position_delta(self, dx: float, dy: float, dz: float, dyaw: float):
        release = self.sim_seconds() + self.command_delay_s
        self._cmd_queue.append((release, "delta", (dx, dy, dz, dyaw)))

    def queue_gripper_toggle(self):
        release = self.sim_seconds() + self.command_delay_s
        self._cmd_queue.append((release, "gripper", None))

    def flush_delayed_commands(self):
        now = self.sim_seconds()
        now_mono = time.monotonic()
        dt = max(0.005, min(0.1, now_mono - self._last_flush_time))
        self._last_flush_time = now_mono

        if self._target_xyz is None:
            self.sync_target_to_ee()

        wz_cmd = 0.0
        while self._cmd_queue and self._cmd_queue[0][0] <= now:
            _, kind, payload = self._cmd_queue.popleft()
            if kind == "delta" and self._target_xyz is not None:
                dx, dy, dz, dyaw = payload
                self._target_xyz[0] = max(self.x_bounds[0], min(self.x_bounds[1], self._target_xyz[0] + dx))
                self._target_xyz[1] = max(self.y_bounds[0], min(self.y_bounds[1], self._target_xyz[1] + dy))
                self._target_xyz[2] = max(self.z_min, min(self.z_max, self._target_xyz[2] + dz))
                self._target_yaw = math.remainder(self._target_yaw + dyaw, 2.0 * math.pi)
            elif kind == "twist":
                vx_t, vy_t, vz_t, wz_cmd = payload
                if self._target_xyz is not None:
                    self._target_xyz[0] = max(self.x_bounds[0], min(self.x_bounds[1], self._target_xyz[0] + vx_t * dt))
                    self._target_xyz[1] = max(self.y_bounds[0], min(self.y_bounds[1], self._target_xyz[1] + vy_t * dt))
                    self._target_xyz[2] = max(self.z_min, min(self.z_max, self._target_xyz[2] + vz_t * dt))
                    self._target_yaw = math.remainder(self._target_yaw + wz_cmd * dt, 2.0 * math.pi)
            elif kind == "gripper":
                self._gripper_closed_state = not self._gripper_closed_state
                target = self.gripper_closed if self._gripper_closed_state else self.gripper_open
                label = "Closing gripper" if self._gripper_closed_state else "Opening gripper"
                # Run gripper action in background thread so keyboard loop stays responsive
                threading.Thread(target=self.gripper, args=(target, label), daemon=True).start()

        ee = self._ee_pose()
        if ee is None or self._target_xyz is None:
            return
        ex_ee, ey_ee, ez_ee, q_cur = ee
        # Keep target within 3 cm of actual EE so holding a key never builds up runaway lag
        max_lead = 0.03
        for i, cur in enumerate((ex_ee, ey_ee, ez_ee)):
            if self._target_xyz[i] - cur > max_lead:
                self._target_xyz[i] = cur + max_lead
            elif self._target_xyz[i] - cur < -max_lead:
                self._target_xyz[i] = cur - max_lead

        err = [
            self._target_xyz[0] - ex_ee,
            self._target_xyz[1] - ey_ee,
            self._target_xyz[2] - ez_ee,
        ]
        dist = math.sqrt(sum(e * e for e in err))

        # PI position controller with gravity-sag compensation and 2.5 mm deadzone
        deadzone = 0.0025
        if dist < deadzone:
            vx = vy = vz = 0.0
        else:
            vel = [0.0, 0.0, 0.0]
            for i in range(3):
                self._err_integral[i] = max(-0.10, min(0.10, self._err_integral[i] + err[i] * dt))
                vel[i] = self.pos_kp * err[i] + self.pos_ki * self._err_integral[i]
            speed = math.sqrt(sum(v * v for v in vel))
            if speed > self.linear_speed and speed > 1e-6:
                s = self.linear_speed / speed
                vel = [v * s for v in vel]
            vx, vy, vz = vel

        if self.enable_adaptive:
            vx, vy, vz = self.adaptive_ctrl.update((vx, vy, vz), (ex_ee, ey_ee, ez_ee), dt, max_speed=self.linear_speed)

        moving = abs(vx) > 1e-4 or abs(vy) > 1e-4 or abs(vz) > 1e-4 or abs(wz_cmd) > 1e-4
        if moving:
            wx, wy, wz_hold = self._orientation_hold_twist(q_cur, self._target_yaw)
            wz = wz_cmd if abs(wz_cmd) > 1e-4 else wz_hold
        else:
            wx = wy = wz = 0.0

        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.base_frame
        msg.twist.linear.x = float(vx)
        msg.twist.linear.y = float(vy)
        msg.twist.linear.z = float(vz)
        msg.twist.angular.x = float(wx)
        msg.twist.angular.y = float(wy)
        msg.twist.angular.z = float(wz)
        self.twist_pub.publish(msg)

    def begin_seeded_trial(self, index: int, rng: random.Random) -> dict:
        """Reset arm & teleport cube using the exact same RNG draw order as Benchmark.run_trial."""
        spawn_x = rng.uniform(*self.spawn_x_range)
        spawn_y = rng.uniform(*self.spawn_y_range)
        spawn_yaw = math.radians(rng.uniform(*self.spawn_yaw_range_deg))
        noise_x = rng.gauss(0.0, self.noise_std)
        noise_y = rng.gauss(0.0, self.noise_std)
        noise_yaw = math.radians(rng.gauss(0.0, self.yaw_noise_deg))

        self._cmd_queue.clear()
        self.adaptive_ctrl.reset()
        self._gripper_closed_state = False
        self.gripper(self.gripper_open, "Opening gripper")
        if not self.move_to_joints(self.ready_joint_names, self.ready_joint_positions, "Returning to ready pose"):
            self.get_logger().warn("MoveIt reset failed; sending direct joint trajectory to ready pose.")
            if self.arm_traj_client.wait_for_server(timeout_sec=3.0):
                goal = FollowJointTrajectory.Goal()
                goal.trajectory.joint_names = list(self.ready_joint_names)
                cur = [float(self.joints.get(n, 0.0)) for n in self.ready_joint_names]
                goal.trajectory.points = [
                    JointTrajectoryPoint(positions=cur, velocities=[0.0] * len(cur), time_from_start=to_duration(0.0)),
                    JointTrajectoryPoint(
                        positions=[float(q) for q in self.ready_joint_positions],
                        velocities=[0.0] * len(cur),
                        time_from_start=to_duration(2.5),
                    ),
                ]
                h = self._wait(self.arm_traj_client.send_goal_async(goal), 5.0)
                if h is not None and h.accepted:
                    self._wait(h.get_result_async(), 5.0)
        self.sync_target_to_ee()
        self.teleport_object(spawn_x, spawn_y, self.spawn_height, spawn_yaw)
        self.sleep_sim(self.settle_time)

        true_pose = self.find_object()
        x, y, z, yaw = true_pose if true_pose else (spawn_x, spawn_y, self.spawn_height, spawn_yaw)
        row = dict.fromkeys(CSV_FIELDS, "")
        row.update(
            trial=index, condition=f"teleop_{self.condition}", seed=self.seed,
            perception_noise_std_m=self.noise_std, perception_yaw_noise_deg=self.yaw_noise_deg,
            command_delay_s=self.command_delay_s, cube_mass_kg=self.cube_mass_kg,
            cube_friction=self.cube_friction,
            cube_x=round(x, 4), cube_y=round(y, 4), cube_z=round(z, 4), cube_yaw_deg=round(math.degrees(yaw), 1),
            perceived_x=round(x + noise_x, 4), perceived_y=round(y + noise_y, 4),
            perceived_yaw_deg=round(math.degrees(yaw + noise_yaw), 1),
            perception_error_m=round(math.hypot(noise_x, noise_y), 4),
            success=False,
        )
        return row, z, self.sim_seconds()

    def score_trial(self, row: dict, initial_z: float, start_sim: float) -> dict:
        row["duration_s"] = round(self.sim_seconds() - start_sim, 2)
        self.sleep_sim(1.0)
        final = self.find_object()
        if final is None:
            row["failure_stage"] = "lost_block"
            return row
        place_error = math.hypot(final[0] - self.place_x, final[1] - self.place_y)
        resting = abs(final[2] - initial_z) < 0.02
        row.update(
            final_x=round(final[0], 4), final_y=round(final[1], 4), final_z=round(final[2], 4),
            resting=resting, place_error_m=round(place_error, 4),
        )
        row["success"] = place_error < self.success_tolerance and resting
        if not row["success"]:
            row["failure_stage"] = "not_resting" if not resting else "off_target"
        return row


def run_teleop_loop(node: TeleopBenchmark):
    if not node.prepare() or not node.start_servo():
        return
    node.sync_target_to_ee()
    if not node.entity_client.wait_for_service(timeout_sec=10.0):
        node.get_logger().warn("/set_entity_state not available; free-driving works, seeded trials disabled.")

    os.makedirs(node.output_dir, exist_ok=True)
    csv_path = os.path.join(
        node.output_dir, f"teleop_{node.condition}_seed{node.seed}_{datetime.now():%Y%m%d_%H%M%S}.csv"
    )
    rng = random.Random(node.seed)
    trial_idx = 0
    active_trial = None  # (row, initial_z, start_sim)
    last_key_time = 0.0
    last_loop_time = time.monotonic()
    active_twist = (0.0, 0.0, 0.0, 0.0)
    successes = 0
    completed = 0

    print(HELP_TEXT)
    print(f"Condition: teleop_{node.condition} | seed={node.seed} | delay={node.command_delay_s}s")
    print(f"Results will be saved to: {csv_path}\nPress 'N' to start Trial 1, or drive freely.")

    old_settings = termios.tcgetattr(sys.stdin)
    try:
        tty.setraw(sys.stdin.fileno())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            while rclpy.ok():
                # Read all pending chars so every discrete keypress is counted 1-to-1
                chars = []
                while select.select([sys.stdin], [], [], 0.0)[0]:
                    chars.append(sys.stdin.read(1).lower())
                if not chars and select.select([sys.stdin], [], [], 0.02)[0]:
                    chars.append(sys.stdin.read(1).lower())
                    while select.select([sys.stdin], [], [], 0.0)[0]:
                        chars.append(sys.stdin.read(1).lower())

                quit_flag = False
                for ch in chars:
                    if ch in ("x", "\x03"):  # x or Ctrl+C
                        quit_flag = True
                        break
                    elif ch in KEY_BINDINGS:
                        dx, dy, dz, dw = KEY_BINDINGS[ch]
                        node.queue_position_delta(
                            dx * node.step_m,
                            dy * node.step_m,
                            dz * node.step_m,
                            dw * node.step_yaw,
                        )
                    elif ch == " ":
                        node.queue_gripper_toggle()
                    elif ch in ("+", "="):
                        node.linear_speed = min(0.25, round(node.linear_speed + 0.02, 2))
                        print(f"\r\n[Speed] linear={node.linear_speed:.2f} m/s\r", end="")
                    elif ch == "-":
                        node.linear_speed = max(0.02, round(node.linear_speed - 0.02, 2))
                        print(f"\r\n[Speed] linear={node.linear_speed:.2f} m/s\r", end="")
                    elif ch == "p":
                        ee = node._ee_pose()
                        if ee:
                            print(
                                f"\r\n[3D Pose] EE=({ee[0]:.3f}, {ee[1]:.3f}, {ee[2]:.3f}, "
                                f"yaw={math.degrees(yaw_from_quaternion(ee[3])):.1f} deg)\r",
                                end="",
                            )
                    elif ch == "n":
                        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
                        print(f"\n===== Starting Trial {trial_idx + 1} =====")
                        active_trial = node.begin_seeded_trial(trial_idx, rng)
                        trial_idx += 1
                        print("Go! Drive to pick and place the cube, then press Enter to score.")
                        tty.setraw(sys.stdin.fileno())
                    elif ch in ("\r", "\n"):
                        if active_trial is not None:
                            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
                            row, init_z, start_s = active_trial
                            row = node.score_trial(row, init_z, start_s)
                            writer.writerow(row)
                            f.flush()
                            completed += 1
                            successes += bool(row["success"])
                            status = "SUCCESS" if row["success"] else f"FAILED ({row['failure_stage']})"
                            print(f"Trial {row['trial'] + 1}: {status} | err={row['place_error_m']} m | {row['duration_s']} s")
                            active_trial = None
                            tty.setraw(sys.stdin.fileno())

                if quit_flag:
                    break

                # Gamepad continuous control
                if any(abs(v) > 0.0 for v in node._joy_twist):
                    jx, jy, jz, jw = node._joy_twist
                    node.queue_twist(
                        jx * node.linear_speed,
                        jy * node.linear_speed,
                        jz * node.linear_speed,
                        jw * node.angular_speed,
                    )

                node.flush_delayed_commands()
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
        if completed > 0:
            print(f"\nDone: {successes}/{completed} successful ({100.0 * successes / completed:.0f}%). Results: {csv_path}")
        else:
            print("\nTeleop exited.")


def main(args=None):
    rclpy.init(args=args)
    node = TeleopBenchmark()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    try:
        run_teleop_loop(node)
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
