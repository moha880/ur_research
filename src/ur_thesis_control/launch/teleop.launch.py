"""Launch MoveIt Servo (servo_server) for xArm 6 teleoperation alongside xarm6_isaac.launch.py.

Usage:
    Terminal 3: ros2 launch ur_thesis_control teleop.launch.py
    Terminal 4: ros2 run ur_thesis_control teleop --ros-args \
                  --params-file $(ros2 pkg prefix ur_thesis_control)/share/ur_thesis_control/config/pick_place_xarm6.yaml \
                  --params-file $(ros2 pkg prefix ur_thesis_control)/share/ur_thesis_control/config/benchmark_xarm6.yaml \
                  -p use_sim_time:=true
"""
import os

from ament_index_python import get_package_share_directory
from launch import LaunchDescription
from launch.actions import OpaqueFunction
from launch_ros.actions import ComposableNodeContainer
from launch_ros.descriptions import ComposableNode
from uf_ros_lib.moveit_configs_builder import MoveItConfigsBuilder
from uf_ros_lib.uf_robot_utils import load_yaml


def launch_setup(context, *args, **kwargs):
    moveit_config = MoveItConfigsBuilder(
        context=context,
        controllers_name="fake_controllers",
        dof="6",
        robot_type="xarm",
        prefix="",
        hw_ns="xarm",
        limited="true",
        ros2_control_plugin="topic_based_ros2_control/TopicBasedSystem",
        add_gripper="true",
    ).to_moveit_configs()

    robot_params = {}
    robot_params.update(moveit_config.robot_description)
    robot_params.update(moveit_config.robot_description_semantic)
    robot_params.update(moveit_config.robot_description_kinematics)
    robot_params.update(moveit_config.joint_limits)

    servo_yaml = load_yaml("ur_thesis_control", "config/servo_xarm6.yaml")
    servo_params = {"moveit_servo": servo_yaml}

    container = ComposableNodeContainer(
        name="xarm_teleop_servo_container",
        namespace="/",
        package="rclcpp_components",
        executable="component_container",
        composable_node_descriptions=[
            ComposableNode(
                package="moveit_servo",
                plugin="moveit_servo::ServoNode",
                name="servo_server",
                parameters=[
                    servo_params,
                    robot_params,
                    {"use_sim_time": True},
                ],
            ),
        ],
        output="screen",
    )
    return [container]


def generate_launch_description():
    return LaunchDescription([OpaqueFunction(function=launch_setup)])
