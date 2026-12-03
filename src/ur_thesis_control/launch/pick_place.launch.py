"""Run the pick-and-place node.  ros2 launch ur_thesis_control pick_place.launch.py [robot:=xarm6|franka]"""
import os

from ament_index_python import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def launch_setup(context, *args, **kwargs):
    robot = LaunchConfiguration("robot").perform(context)
    config = os.path.join(get_package_share_directory("ur_thesis_control"), "config", f"pick_place_{robot}.yaml")
    if not os.path.exists(config):
        raise RuntimeError(f"No settings file for robot '{robot}': {config}")
    return [
        Node(
            package="ur_thesis_control",
            executable="pick_place",
            name="pick_place",
            output="screen",
            parameters=[config, {"use_sim_time": True}],  # follow Isaac Sim's /clock
        )
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("robot", default_value="xarm6", description="xarm6 or franka"),
            OpaqueFunction(function=launch_setup),
        ]
    )
