"""Run the automated pick-and-place benchmark.

    ros2 launch ur_thesis_control benchmark.launch.py
    ros2 launch ur_thesis_control benchmark.launch.py condition:=noise_1cm perception_noise_std:=0.01 trials:=20

Any argument left empty uses the value in config/benchmark_xarm6.yaml.
"""
import os

from ament_index_python import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _str_to_bool(val: str) -> bool:
    return val.strip().lower() in ("true", "1", "yes", "on")


OVERRIDES = {  # launch argument -> type
    "condition": str,
    "trials": int,
    "seed": int,
    "perception_noise_std": float,
    "perception_yaw_noise_deg": float,
    "perception_noise_mode": str,
    "perception_jitter_std": float,
    "command_delay_s": float,
    "adaptive_recovery": _str_to_bool,
    "enable_filtering": _str_to_bool,
    "enable_grasp_check": _str_to_bool,
    "enable_retries": _str_to_bool,
    "enable_slip_check": _str_to_bool,
    "max_grasp_retries": int,
    "perception_samples": int,
    "retry_search_step": float,
    "retry_strategy": str,
    "finger_half_span": float,
    "enable_encoder_force": _str_to_bool,
    "contact_z_threshold": float,
    "cube_mass_kg": float,
    "cube_friction": float,
    "spawn_height": float,
}


def launch_setup(context, *args, **kwargs):
    config_dir = os.path.join(get_package_share_directory("ur_thesis_control"), "config")
    robot = LaunchConfiguration("robot").perform(context)
    for name in (f"pick_place_{robot}.yaml", f"benchmark_{robot}.yaml"):
        if not os.path.exists(os.path.join(config_dir, name)):
            raise RuntimeError(f"No settings file for robot '{robot}': {os.path.join(config_dir, name)}")
    overrides = {"use_sim_time": True}
    for name, kind in OVERRIDES.items():
        value = LaunchConfiguration(name).perform(context)
        if value != "":
            overrides[name] = kind(value)
    return [
        Node(
            package="ur_thesis_control",
            executable="benchmark",
            name="benchmark",
            output="screen",
            parameters=[
                os.path.join(config_dir, f"pick_place_{robot}.yaml"),
                os.path.join(config_dir, f"benchmark_{robot}.yaml"),
                overrides,
            ],
        )
    ]


def generate_launch_description():
    arguments = [DeclareLaunchArgument("robot", default_value="xarm6")]
    arguments += [DeclareLaunchArgument(name, default_value="") for name in OVERRIDES]
    return LaunchDescription(arguments + [OpaqueFunction(function=launch_setup)])
