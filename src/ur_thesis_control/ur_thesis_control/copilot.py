"""Shared-autonomy copilot: blends human teleop twist with an autonomous policy.

The autonomous policy is a proportional controller that follows the same
pick-and-place state machine as the full-autonomy benchmark (approach → descend →
grasp → lift → transit → lower → release → retreat).  At every servo tick the
copilot computes:

    twist_out = (1 − α) · twist_human  +  α · twist_auto

where α ∈ [0, 1] is the **autonomy level** (parameter or ]/[ keys at runtime).
  α = 0  → pure teleop (Stage 2 baseline)
  α = 1  → fully guided by policy (human can still steer the residual)

The gripper is **always human-triggered** (Space key), but the copilot prints a
prompt when the state machine thinks the human should grasp or release.

Controls (same as teleop, plus):
  ] / [       : Increase / decrease autonomy level (α) by 0.1
  1–5         : Preset α = 0.0 / 0.25 / 0.5 / 0.75 / 1.0
"""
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
from enum import Enum, auto

import rclpy
from geometry_msgs.msg import TwistStamped
from rclpy.executors import MultiThreadedExecutor
from rclpy.time import Time as RclpyTime
from tf2_ros import TransformException

from ur_thesis_control.adaptive_control import AdaptiveArbitrator
from ur_thesis_control.benchmark import CSV_FIELDS
from ur_thesis_control.teleop import TeleopBenchmark, KEY_BINDINGS


# ── Autonomous-policy states ────────────────────────────────────────────────
class Phase(Enum):
    IDLE = auto()
    APPROACH = auto()   # move above the perceived block position
    DESCEND = auto()    # go straight down to grasp height
    WAIT_GRASP = auto() # hovering at grasp height, waiting for human to close gripper
    LIFT = auto()       # move straight up after grasp
    TRANSIT = auto()    # move above the place spot
    LOWER = auto()      # go down to place height
    WAIT_RELEASE = auto()  # hovering at place height, waiting for human to open gripper
    RETREAT = auto()    # move up and away
    DONE = auto()


# Extended CSV with copilot-specific columns
COPILOT_CSV_FIELDS = CSV_FIELDS + ["autonomy_level"]


class CopilotBenchmark(TeleopBenchmark):
    """TeleopBenchmark + autonomous twist policy + linear blending."""

    def __init__(self):
        super().__init__()
        p = self.declare_parameter
        # Autonomy blending (with optional online disagreement-aware adaptation)
        self.alpha = p("autonomy_level", 0.5).value
        self.adaptive_alpha = p("adaptive_alpha", True).value
        self.arbitrator = AdaptiveArbitrator(base_alpha=self.alpha)
        # Proportional controller gains
        self.auto_xy_gain = p("auto_xy_gain", 2.5).value      # (m/s) / m
        self.auto_z_gain = p("auto_z_gain", 2.5).value
        self.auto_max_speed = p("auto_max_speed", 0.32).value  # m/s cap

        # We already have a TF buffer from PickPlace, but it only listens for
        # object_frame.  Reuse it for EE lookups too – same Buffer works.
        # (self.tf_buffer and self.tf_listener are set up in pick_place.py)

        # Policy state
        self._phase = Phase.IDLE
        self._target_pick = None   # (x, y, z, yaw) perceived pick pose
        self._target_place = None  # (x, y, z) place pose (from config)
        self._pick_z = None        # z of the block surface (for approach/descend heights)
        self._grasp_prompted = False
        self._release_prompted = False
        self._gripper_busy_until = 0.0

    # ── EE position via TF ───────────────────────────────────────────────
    def _ee_position(self):
        """Return (x, y, z) of the TCP in base_frame, or None."""
        try:
            tf = self.tf_buffer.lookup_transform(
                self.base_frame, self.ee_link, RclpyTime()
            )
            t = tf.transform.translation
            return (t.x, t.y, t.z)
        except TransformException:
            return None

    # ── Autonomous twist policy ──────────────────────────────────────────
    def _proportional_twist(self, ex, ey, ez):
        """P-controller with deadzone: returns (vx, vy, vz) capped at auto_max_speed."""
        dist = math.sqrt(ex * ex + ey * ey + ez * ez)
        if dist < 0.005:          # 5 mm deadzone — prevents jitter near the target
            return (0.0, 0.0, 0.0)
        gain_xy = self.auto_xy_gain
        gain_z = self.auto_z_gain
        vx = gain_xy * ex
        vy = gain_xy * ey
        vz = gain_z * ez
        speed = math.sqrt(vx * vx + vy * vy + vz * vz)
        if speed > self.auto_max_speed:
            scale = self.auto_max_speed / speed
            vx *= scale
            vy *= scale
            vz *= scale
        return (vx, vy, vz)

    def compute_auto_twist(self):
        """Return (vx, vy, vz, wz) the autonomous policy wants right now."""
        if self._phase in (Phase.IDLE, Phase.DONE, Phase.WAIT_GRASP, Phase.WAIT_RELEASE):
            return (0.0, 0.0, 0.0, 0.0)

        ee = self._ee_position()
        if ee is None:
            return (0.0, 0.0, 0.0, 0.0)
        ex_ee, ey_ee, ez_ee = ee

        # Target depends on current phase
        if self._phase == Phase.APPROACH:
            tx, ty = self._target_pick[0], self._target_pick[1]
            tz = self._pick_z + self.approach_height
        elif self._phase == Phase.DESCEND:
            tx, ty = self._target_pick[0], self._target_pick[1]
            tz = self._pick_z + self.grasp_z_offset
        elif self._phase == Phase.LIFT:
            tx, ty = self._target_pick[0], self._target_pick[1]
            tz = self._pick_z + self.approach_height
        elif self._phase == Phase.TRANSIT:
            tx, ty = self.place_x, self.place_y
            tz = self._pick_z + self.approach_height + self.place_clearance
        elif self._phase == Phase.LOWER:
            tx, ty = self.place_x, self.place_y
            tz = self._pick_z + self.place_clearance
        elif self._phase == Phase.RETREAT:
            tx, ty = self.place_x, self.place_y
            tz = self._pick_z + self.approach_height + self.place_clearance
        else:
            return (0.0, 0.0, 0.0, 0.0)

        # Compute error from TCP to target.
        # Note: ee_position() returns link_tcp position in base_frame,
        # but pick_place._hand_pose adds tcp_offset to z because MoveIt plans
        # for ee_link (above TCP).  Since Servo moves ee_link, the TCP is at
        # the actual fingertip.  The TF lookup gives us the *actual* TCP.
        err_x = tx - ex_ee
        err_y = ty - ey_ee
        err_z = tz - ez_ee
        vx, vy, vz = self._proportional_twist(err_x, err_y, err_z)
        return (vx, vy, vz, 0.0)   # no yaw correction via twist for now

    # ── Phase transitions ────────────────────────────────────────────────
    def _update_phase(self):
        """Advance the state machine based on the current EE position and gripper."""
        ee = self._ee_position()
        if ee is None or self._phase in (Phase.IDLE, Phase.DONE):
            return

        ex, ey, ez = ee
        NEAR_XY = 0.02   # metres
        NEAR_Z = 0.015

        grip_pos = self.gripper_position()
        is_open = abs(grip_pos - self.gripper_open) < 0.1  # near fully open

        if self._phase == Phase.APPROACH:
            tx, ty = self._target_pick[0], self._target_pick[1]
            tz = self._pick_z + self.approach_height
            if math.hypot(ex - tx, ey - ty) < NEAR_XY and abs(ez - tz) < NEAR_Z:
                self._phase = Phase.DESCEND
                self.get_logger().info("[Copilot] Phase: DESCEND")

        elif self._phase == Phase.DESCEND:
            tx, ty = self._target_pick[0], self._target_pick[1]
            tz = self._pick_z + self.grasp_z_offset
            if math.hypot(ex - tx, ey - ty) < NEAR_XY and abs(ez - tz) < NEAR_Z:
                self._phase = Phase.WAIT_GRASP
                self.get_logger().info("[Copilot] Phase: WAIT_GRASP — press Space to close gripper")
                self._grasp_prompted = True

        elif self._phase == Phase.WAIT_GRASP:
            # Wait until human closes gripper AND gripper motion has finished
            if self._gripper_closed_state and self.sim_seconds() >= self._gripper_busy_until and grip_pos > 0.30:
                self._phase = Phase.LIFT
                self.get_logger().info("[Copilot] Phase: LIFT")

        elif self._phase == Phase.LIFT:
            tz = self._pick_z + self.approach_height
            if abs(ez - tz) < NEAR_Z:
                self._phase = Phase.TRANSIT
                self.get_logger().info("[Copilot] Phase: TRANSIT")

        elif self._phase == Phase.TRANSIT:
            tx, ty = self.place_x, self.place_y
            tz = self._pick_z + self.approach_height + self.place_clearance
            if math.hypot(ex - tx, ey - ty) < NEAR_XY and abs(ez - tz) < NEAR_Z:
                self._phase = Phase.LOWER
                self.get_logger().info("[Copilot] Phase: LOWER")

        elif self._phase == Phase.LOWER:
            tz = self._pick_z + self.place_clearance
            if abs(ez - tz) < NEAR_Z:
                self._phase = Phase.WAIT_RELEASE
                self.get_logger().info("[Copilot] Phase: WAIT_RELEASE — press Space to release")
                self._release_prompted = True

        elif self._phase == Phase.WAIT_RELEASE:
            if (not self._gripper_closed_state) and self.sim_seconds() >= self._gripper_busy_until and is_open:
                self._phase = Phase.RETREAT
                self.get_logger().info("[Copilot] Phase: RETREAT")

        elif self._phase == Phase.RETREAT:
            tz = self._pick_z + self.approach_height + self.place_clearance
            if abs(ez - tz) < NEAR_Z:
                self._phase = Phase.DONE
                self.get_logger().info("[Copilot] Phase: DONE — press Enter to score")

    # ── Override flush to blend ──────────────────────────────────────────
    def flush_delayed_commands(self):
        """Process delayed commands, blending human twist with autonomous policy + MRAC smoothing."""
        now = self.sim_seconds()
        now_mono = time.monotonic()
        dt = max(0.005, min(0.1, now_mono - self._last_flush_time))
        self._last_flush_time = now_mono

        human_twist = (0.0, 0.0, 0.0, 0.0)
        while self._cmd_queue and self._cmd_queue[0][0] <= now:
            _, kind, payload = self._cmd_queue.popleft()
            if kind == "twist":
                human_twist = payload
            elif kind == "gripper":
                # Gripper is always human-controlled (no blending)
                self._gripper_closed_state = not self._gripper_closed_state
                self._gripper_busy_until = now + self.gripper_move_time + 0.5
                target = self.gripper_closed if self._gripper_closed_state else self.gripper_open
                label = "Closing gripper" if self._gripper_closed_state else "Opening gripper"
                threading.Thread(target=self.gripper, args=(target, label), daemon=True).start()

        # Update phase based on current state
        self._update_phase()

        # Blend human + auto (adaptively yielding when human corrects perception noise)
        auto_twist = self.compute_auto_twist()
        if self.adaptive_alpha:
            self.arbitrator.base_alpha = self.alpha
            alpha = self.arbitrator.update(human_twist, auto_twist, dt)
        else:
            alpha = self.alpha
        blended = tuple(
            (1.0 - alpha) * h + alpha * a
            for h, a in zip(human_twist, auto_twist)
        )

        # Apply MRAC adaptive velocity shaper + workspace bounds + orientation hold
        ee = self._ee_pose()
        ee_pos = (ee[0], ee[1], ee[2]) if ee is not None else None
        vx, vy, vz = blended[0], blended[1], blended[2]
        if self.enable_adaptive:
            max_spd = max(self.linear_speed, self.auto_max_speed)
            vx, vy, vz = self.adaptive_ctrl.update((vx, vy, vz), ee_pos, dt, max_speed=max_spd)

        wx = wy = 0.0
        wz_cmd = float(blended[3])
        wz = wz_cmd
        if ee is not None:
            ex_ee, ey_ee, ez_ee, q_cur = ee
            if (ex_ee <= self.x_bounds[0] and vx < 0.0) or (ex_ee >= self.x_bounds[1] and vx > 0.0):
                vx = 0.0
            if (ey_ee <= self.y_bounds[0] and vy < 0.0) or (ey_ee >= self.y_bounds[1] and vy > 0.0):
                vy = 0.0
            if (ez_ee <= self.z_min and vz < 0.0) or (ez_ee >= self.z_max and vz > 0.0):
                vz = 0.0
            if abs(wz_cmd) > 1e-4:
                self._target_yaw = math.remainder(self._target_yaw + wz_cmd * dt, 2.0 * math.pi)
            moving = abs(vx) > 1e-4 or abs(vy) > 1e-4 or abs(vz) > 1e-4 or abs(wz_cmd) > 1e-4
            if moving:
                wx, wy, wz_hold = self._orientation_hold_twist(q_cur, self._target_yaw)
                wz = wz_cmd if abs(wz_cmd) > 1e-4 else wz_hold
            else:
                wx = wy = wz = 0.0

        # Publish blended twist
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

    # ── Override begin_seeded_trial to init policy ───────────────────────
    def begin_seeded_trial(self, index, rng):
        result = super().begin_seeded_trial(index, rng)
        row, z, start_sim = result
        # Set up the autonomous policy targets from the perceived position
        px = float(row["perceived_x"])
        py = float(row["perceived_y"])
        pyaw = math.radians(float(row["perceived_yaw_deg"]))
        self._target_pick = (px, py, z, pyaw)
        self._pick_z = z
        self._target_place = (self.place_x, self.place_y, z + self.place_clearance)
        self._phase = Phase.APPROACH
        self._grasp_prompted = False
        self._release_prompted = False
        self._gripper_busy_until = 0.0
        self.get_logger().info(f"[Copilot] Policy active: α={self.alpha:.2f} | Phase: APPROACH")
        # Add autonomy_level to row
        row["autonomy_level"] = self.alpha
        return (row, z, start_sim)


# ── Main loop (adapted from teleop.py) ───────────────────────────────────
COPILOT_HELP = """
=== xArm 6 Shared-Autonomy Copilot ===
  W/S : +X/-X    A/D : +Y/-Y    R/F : +Z/-Z    Q/E : +Yaw/-Yaw
  Space : Toggle gripper    +/- : Speed    N : New trial    Enter : Score    X : Quit
  ] / [ : Increase / decrease autonomy (α)    1-5 : Preset α
"""


def run_copilot_loop(node: CopilotBenchmark):
    if not node.prepare() or not node.start_servo():
        return
    if not node.entity_client.wait_for_service(timeout_sec=10.0):
        node.get_logger().warn("/set_entity_state not available; free-driving works, seeded trials disabled.")

    os.makedirs(node.output_dir, exist_ok=True)
    csv_path = os.path.join(
        node.output_dir,
        f"copilot_a{node.alpha:.2f}_{node.condition}_seed{node.seed}_{datetime.now():%Y%m%d_%H%M%S}.csv",
    )
    rng = random.Random(node.seed)
    trial_idx = 0
    active_trial = None
    last_key_time = 0.0
    active_twist = (0.0, 0.0, 0.0, 0.0)
    successes = 0
    completed = 0

    print(COPILOT_HELP)
    print(f"Condition: copilot_{node.condition} | α={node.alpha:.2f} | seed={node.seed} | delay={node.command_delay_s}s")
    print(f"Results → {csv_path}\nPress 'N' to start Trial 1.")

    old_settings = termios.tcgetattr(sys.stdin)
    try:
        tty.setraw(sys.stdin.fileno())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COPILOT_CSV_FIELDS)
            writer.writeheader()
            while rclpy.ok():
                # Read every pending key so quick presses (gripper, Enter) are never dropped
                chars = []
                while select.select([sys.stdin], [], [], 0.0)[0]:
                    chars.append(sys.stdin.read(1).lower())
                if not chars and select.select([sys.stdin], [], [], 0.02)[0]:
                    chars.append(sys.stdin.read(1).lower())
                    while select.select([sys.stdin], [], [], 0.0)[0]:
                        chars.append(sys.stdin.read(1).lower())

                quit_flag = False
                for ch in chars:
                    if ch in ("x", "\x03"):
                        quit_flag = True
                        break
                    elif ch in KEY_BINDINGS:
                        dx, dy, dz, dw = KEY_BINDINGS[ch]
                        active_twist = (
                            dx * node.linear_speed,
                            dy * node.linear_speed,
                            dz * node.linear_speed,
                            dw * node.angular_speed,
                        )
                        last_key_time = time.monotonic()
                    elif ch == " ":
                        node.queue_gripper_toggle()
                    elif ch in ("+", "="):
                        node.linear_speed = min(0.40, round(node.linear_speed + 0.03, 2))
                        print(f"\r\n[Speed] linear={node.linear_speed:.2f} m/s\r", end="")
                    elif ch == "-":
                        node.linear_speed = max(0.02, round(node.linear_speed - 0.02, 2))
                        print(f"\r\n[Speed] linear={node.linear_speed:.2f} m/s\r", end="")
                    elif ch == "]":
                        node.alpha = min(1.0, round(node.alpha + 0.1, 2))
                        print(f"\r\n[Autonomy] α = {node.alpha:.2f}\r", end="")
                    elif ch == "[":
                        node.alpha = max(0.0, round(node.alpha - 0.1, 2))
                        print(f"\r\n[Autonomy] α = {node.alpha:.2f}\r", end="")
                    elif ch in ("1", "2", "3", "4", "5"):
                        presets = {"1": 0.0, "2": 0.25, "3": 0.5, "4": 0.75, "5": 1.0}
                        node.alpha = presets[ch]
                        print(f"\r\n[Autonomy] α = {node.alpha:.2f}\r", end="")
                    elif ch == "n":
                        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
                        print(f"\n===== Starting Trial {trial_idx + 1} (α={node.alpha:.2f}) =====")
                        active_trial = node.begin_seeded_trial(trial_idx, rng)
                        trial_idx += 1
                        print("Go! The copilot will guide you. Press Space for gripper, Enter to score.")
                        tty.setraw(sys.stdin.fileno())
                    elif ch in ("\r", "\n"):
                        if active_trial is not None:
                            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
                            row, init_z, start_s = active_trial
                            row = node.score_trial(row, init_z, start_s)
                            row["autonomy_level"] = node.alpha
                            writer.writerow(row)
                            f.flush()
                            completed += 1
                            successes += bool(row["success"])
                            status = "SUCCESS" if row["success"] else f"FAILED ({row['failure_stage']})"
                            print(
                                f"Trial {row['trial'] + 1}: {status} | err={row['place_error_m']} m "
                                f"| {row['duration_s']} s | α={row['autonomy_level']}"
                            )
                            active_trial = None
                            node._phase = Phase.IDLE
                            tty.setraw(sys.stdin.fileno())

                if quit_flag:
                    break

                # Build human twist from keyboard hold / gamepad
                if time.monotonic() - last_key_time < 0.18:
                    node.queue_twist(*active_twist)
                elif any(abs(v) > 0.0 for v in node._joy_twist):
                    jx, jy, jz, jw = node._joy_twist
                    node.queue_twist(
                        jx * node.linear_speed, jy * node.linear_speed,
                        jz * node.linear_speed, jw * node.angular_speed,
                    )
                else:
                    node.queue_twist(0.0, 0.0, 0.0, 0.0)

                node.flush_delayed_commands()
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
        if completed > 0:
            print(
                f"\nDone: {successes}/{completed} successful "
                f"({100.0 * successes / completed:.0f}%). Results: {csv_path}"
            )
        else:
            print("\nCopilot exited.")


def main(args=None):
    rclpy.init(args=args)
    node = CopilotBenchmark()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    try:
        run_copilot_loop(node)
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
