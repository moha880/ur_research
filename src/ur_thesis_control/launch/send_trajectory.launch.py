from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    controller_arg = DeclareLaunchArgument(
        "controller",
        default_value="joint_trajectory_controller",
        description=(
            "Trajectory controller to send goals to. Use joint_trajectory_controller "
            "with fake hardware, scaled_joint_trajectory_controller with URSim or a real robot."
        ),
    )
    waypoints_arg = DeclareLaunchArgument(
        "waypoints_file",
        default_value=PathJoinSubstitution(
            [FindPackageShare("ur_thesis_control"), "config", "waypoints.yaml"]
        ),
        description="YAML file with joint names, positions and times.",
    )

    sender = Node(
        package="ur_thesis_control",
        executable="send_trajectory",
        name="ur_trajectory_sender",
        output="screen",
        parameters=[
            LaunchConfiguration("waypoints_file"),
            {"controller": LaunchConfiguration("controller")},
        ],
    )

    return LaunchDescription([controller_arg, waypoints_arg, sender])
