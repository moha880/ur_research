"""Automated pick-and-place benchmark (full-autonomy condition).

For each trial: open the gripper, move the arm to its ready pose, teleport the block to a random
pose (via Isaac Sim's /set_entity_state service), read the block's true pose, add perception noise,
run the pick-and-place on the *perceived* pose, and score where the block really ended up.

Reproducible by design: with the same seed, every condition sees exactly the same block poses and
the same random draws, so conditions can be compared trial by trial. Results go to a CSV file.

Settings: config/benchmark_xarm6.yaml (plus the robot settings in pick_place_xarm6.yaml).
"""
import csv
import math
import os
import random
import subprocess
import sys
import threading
from datetime import datetime

import rclpy
from rclpy.executors import MultiThreadedExecutor
from simulation_interfaces.msg import Result
from simulation_interfaces.srv import SetEntityState

from ur_thesis_control.pick_place import PickPlace

CSV_FIELDS = [
    "trial", "condition", "seed", "perception_noise_std_m", "perception_yaw_noise_deg",
    "command_delay_s", "cube_mass_kg", "cube_friction",
    "cube_x", "cube_y", "cube_z", "cube_yaw_deg",
    "perceived_x", "perceived_y", "perceived_yaw_deg", "perception_error_m",
    "success", "failure_stage", "final_x", "final_y", "final_z", "resting", "place_error_m", "duration_s",
    "retry_strategy", "grasp_attempts", "max_nudge_m",
    # Settings and diagnostics, so every results file says exactly how it was produced
    "noise_mode", "jitter_std_m", "enable_filtering", "enable_grasp_check", "enable_retries", "enable_slip_check",
    "perception_samples", "max_attempts", "finger_half_span_m", "contact_events", "rotate_probes", "code_version",
]


def code_version() -> str:
    """Short git commit of this package's source, with +dirty if it has uncommitted changes."""
    # With colcon --symlink-install this file links back into src/ur_thesis_control; check the whole package.
    pkg = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    try:
        commit = subprocess.run(["git", "-C", pkg, "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, timeout=5).stdout.strip()
        dirty = subprocess.run(["git", "-C", pkg, "status", "--porcelain", "--", "."],
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return (commit + ("+dirty" if dirty else "")) if commit else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class Benchmark(PickPlace):
    def __init__(self):
        super().__init__("benchmark")
        p = self.declare_parameter
        self.trials = p("trials", 10).value
        self.seed = p("seed", 0).value
        self.condition = p("condition", "nominal").value
        self.noise_std = p("perception_noise_std", 0.0).value  # metres, per axis (x and y)
        self.yaw_noise_deg = p("perception_yaw_noise_deg", 0.0).value
        self.noise_mode = p("perception_noise_mode", "bias_jitter").value  # "bias_jitter" or "iid"
        self.jitter_std = p("perception_jitter_std", 0.003).value  # per-observation jitter in bias_jitter mode
        self.cube_mass_kg = p("cube_mass_kg", 0.1).value       # logged physics condition (set in Isaac Sim)
        self.cube_friction = p("cube_friction", 0.5).value     # logged physics condition (set in Isaac Sim)
        self.spawn_x_range = list(p("spawn_x_range", [0.30, 0.42]).value)
        self.spawn_y_range = list(p("spawn_y_range", [-0.12, 0.12]).value)
        self.spawn_yaw_range_deg = list(p("spawn_yaw_range_deg", [-45.0, 45.0]).value)
        self.spawn_height = p("spawn_height", 0.025).value  # block centre height when teleported
        self.settle_time = p("settle_time", 1.5).value  # seconds to let the block settle
        self.object_entity = p("object_entity", "/target_cube").value  # prim path in Isaac Sim
        self.success_tolerance = p("success_tolerance", 0.03).value  # metres from the place target
        self.ready_joint_names = list(p("ready_joint_names", [f"joint{i}" for i in range(1, 7)]).value)
        self.ready_joint_positions = list(p("ready_joint_positions", [0.0] * 6).value)  # radians
        self.output_dir = os.path.expanduser(p("output_dir", "~/thesis_ws/results").value)
        self.entity_client = self.create_client(SetEntityState, "/set_entity_state")
        self.code_version = code_version()

    def sim_seconds(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def teleport_object(self, x: float, y: float, z: float, yaw: float) -> bool:
        req = SetEntityState.Request()
        req.entity = self.object_entity
        req.state.pose.position.x, req.state.pose.position.y, req.state.pose.position.z = x, y, z
        req.state.pose.orientation.z = math.sin(yaw / 2.0)
        req.state.pose.orientation.w = math.cos(yaw / 2.0)
        if hasattr(req, "set_pose"):  # newer versions of the interface have these flags
            req.set_pose, req.set_twist = True, True
        response = self._wait(self.entity_client.call_async(req), 10.0)
        if response is None or response.result.result != Result.RESULT_OK:
            message = "no response" if response is None else response.result.error_message
            self.get_logger().error(f"Could not move {self.object_entity}: {message}")
            return False
        return True

    def run_trial(self, index: int, rng: random.Random) -> dict:
        # Draw every random number up front, in a fixed order, so all conditions get identical trials.
        spawn_x = rng.uniform(*self.spawn_x_range)
        spawn_y = rng.uniform(*self.spawn_y_range)
        spawn_yaw = math.radians(rng.uniform(*self.spawn_yaw_range_deg))
        noise_x = rng.gauss(0.0, self.noise_std)
        noise_y = rng.gauss(0.0, self.noise_std)
        noise_yaw = math.radians(rng.gauss(0.0, self.yaw_noise_deg))

        row = dict.fromkeys(CSV_FIELDS, "")
        row.update(trial=index, condition=self.condition, seed=self.seed,
                   perception_noise_std_m=self.noise_std, perception_yaw_noise_deg=self.yaw_noise_deg,
                   command_delay_s=self.command_delay_s, cube_mass_kg=self.cube_mass_kg,
                   cube_friction=self.cube_friction, success=False,
                   noise_mode=self.noise_mode, jitter_std_m=self.jitter_std,
                   enable_filtering=self.enable_filtering, enable_grasp_check=self.enable_grasp_check,
                   enable_retries=self.enable_retries, enable_slip_check=self.enable_slip_check,
                   perception_samples=self.perception_samples if self.enable_filtering else 1,
                   max_attempts=(self.max_grasp_retries + 1) if self.enable_retries else 1,
                   finger_half_span_m=self.finger_half_span, code_version=self.code_version)

        # 1. Reset the robot
        self.gripper(self.gripper_open, "Opening gripper")
        if not self.move_to_joints(self.ready_joint_names, self.ready_joint_positions, "Returning to ready pose"):
            row["failure_stage"] = "reset_arm"
            return row

        # 2. Reset the block
        if not self.teleport_object(spawn_x, spawn_y, self.spawn_height, spawn_yaw):
            row["failure_stage"] = "reset_block"
            return row
        self.sleep_sim(self.settle_time)
        true_pose = self.find_object()
        if true_pose is None:
            row["failure_stage"] = "reset_block"
            return row
        x, y, z, yaw = true_pose
        row.update(cube_x=round(x, 4), cube_y=round(y, 4), cube_z=round(z, 4), cube_yaw_deg=round(math.degrees(yaw), 1))

        # 3. Perception: what the robot believes, versus the truth
        px, py, pyaw = x + noise_x, y + noise_y, yaw + noise_yaw
        row.update(perceived_x=round(px, 4), perceived_y=round(py, 4), perceived_yaw_deg=round(math.degrees(pyaw), 1),
                   perception_error_m=round(math.hypot(noise_x, noise_y), 4))

        # 4. Act on the perceived pose (with noisy sensor re-observation if filtering or retries enabled)
        sensor_rng = random.Random(self.seed * 10000 + index + 1)

        def noisy_re_observe():
            obs = self.find_object(timeout=2.0)
            if obs is None:
                return None
            ox, oy, oz, oyaw = obs
            if self.noise_mode == "iid":
                return (
                    ox + sensor_rng.gauss(0.0, self.noise_std),
                    oy + sensor_rng.gauss(0.0, self.noise_std),
                    oz,
                    oyaw + math.radians(sensor_rng.gauss(0.0, self.yaw_noise_deg)),
                )
            # Persistent per-trial calibration/segmentation bias + small per-frame jitter
            return (
                ox + noise_x + sensor_rng.gauss(0.0, self.jitter_std),
                oy + noise_y + sensor_rng.gauss(0.0, self.jitter_std),
                oz,
                oyaw + noise_yaw + math.radians(sensor_rng.gauss(0.0, 0.5)),
            )

        max_nudge_m = 0.0

        def on_grasp_fail(attempt, grip):
            nonlocal max_nudge_m
            after = self.find_object(timeout=1.0)
            if after is not None:
                nudge = math.hypot(after[0] - x, after[1] - y)
                max_nudge_m = max(max_nudge_m, nudge)
                self.get_logger().info(
                    f"[Nudge] attempt {attempt + 1} (grip={grip:.3f}): "
                    f"block moved {nudge * 1000.0:.1f} mm from initial true pose"
                )

        need_re_obs = self.enable_filtering or self.enable_retries
        start = self.sim_seconds()
        failed_step = self.pick_and_place(
            px, py, z, pyaw,
            re_observe_fn=noisy_re_observe if need_re_obs else None,
            on_grasp_fail_fn=on_grasp_fail,
        )
        row["duration_s"] = round(self.sim_seconds() - start, 2)
        row["retry_strategy"] = self.retry_strategy if self.enable_retries else "none"
        row["grasp_attempts"] = getattr(self, "last_grasp_attempts", 1)
        row["max_nudge_m"] = round(max_nudge_m, 4)
        row["contact_events"] = getattr(self, "last_contact_events", 0)
        row["rotate_probes"] = getattr(self, "last_rotate_probes", 0)

        # 5. Score against where the block really is now
        self.sleep_sim(1.0)
        final = self.find_object()
        if final is None:
            row["failure_stage"] = failed_step or "lost_block"
            return row
        place_error = math.hypot(final[0] - self.place_x, final[1] - self.place_y)
        resting = abs(final[2] - z) < 0.02  # back on the table, not stuck in the gripper or knocked over
        row.update(
            final_x=round(final[0], 4),
            final_y=round(final[1], 4),
            final_z=round(final[2], 4),
            resting=resting,
            place_error_m=round(place_error, 4),
        )
        row["success"] = failed_step is None and place_error < self.success_tolerance and resting
        if not row["success"]:
            row["failure_stage"] = failed_step or ("not_resting" if not resting else "off_target")
        return row

    def run_benchmark(self) -> bool:
        log = self.get_logger()
        if not self.prepare():
            return False
        if not self.entity_client.wait_for_service(timeout_sec=10.0):
            log.error("/set_entity_state not available. Enable the isaacsim.ros2.sim_control extension in Isaac Sim.")
            return False

        os.makedirs(self.output_dir, exist_ok=True)
        log.info(
            f"Condition {self.condition}, seed {self.seed}: noise {self.noise_std * 100:.1f} cm ({self.noise_mode}), "
            f"filtering={self.enable_filtering}, grasp_check={self.enable_grasp_check}, retries={self.enable_retries} "
            f"({self.retry_strategy}, max {self.max_grasp_retries + 1} attempts), slip_check={self.enable_slip_check}, "
            f"code {self.code_version}"
        )
        if self.code_version.endswith("+dirty") or self.code_version == "unknown":
            log.warn("The controller code has uncommitted changes (or no git info): commit before final runs.")
        path = os.path.join(self.output_dir, f"{self.condition}_seed{self.seed}_{datetime.now():%Y%m%d_%H%M%S}.csv")
        rng = random.Random(self.seed)
        successes = 0
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for i in range(self.trials):
                log.info(f"===== Trial {i + 1}/{self.trials} ({self.condition}) =====")
                row = self.run_trial(i, rng)
                writer.writerow(row)
                f.flush()
                successes += bool(row["success"])
                outcome = "SUCCESS" if row["success"] else f"FAILED at {row['failure_stage']}"
                log.info(f"Trial {i + 1}: {outcome} | place error {row['place_error_m']} m | {row['duration_s']} s")
        log.info(f"Done: {successes}/{self.trials} successful ({100.0 * successes / max(self.trials, 1):.0f}%). Results: {path}")
        return True


def main(args=None):
    rclpy.init(args=args)
    node = Benchmark()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    ok = False
    try:
        ok = node.run_benchmark()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    sys.exit(0 if ok else 1)  # non-zero when MoveIt or Isaac Sim was not reachable


if __name__ == "__main__":
    main()
