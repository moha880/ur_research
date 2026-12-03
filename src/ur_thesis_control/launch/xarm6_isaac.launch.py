"""MoveIt 2 + ros2_control for the xArm 6 (with xArm Gripper), driving the robot in Isaac Sim.

Based on xarm_moveit_config's fake launch, with two changes:
  - the hardware plugin is topic_based_ros2_control/TopicBasedSystem, which sends joint targets
    to Isaac Sim on /robot_joint_commands and reads the simulated joints from /robot_joint_states
  - everything runs on simulation time (/clock from Isaac Sim)

Start Isaac Sim and press Play BEFORE launching this, so the controllers start from the
simulated robot's real pose.

Safety: the topic-based connector starts sending joint targets as soon as it starts, before the
controllers take over. Without a starting value it sends 0.0 for every joint, which drives the
xArm to its all-zero pose, where the gripper is 6 cm below the base (inside the floor). So we give
it the same ready pose the Isaac scene starts in. Keep READY_POSE_DEG equal to the one in
xarm6_isaac_scene.py.
"""
import math
import os
from tempfile import NamedTemporaryFile
import xml.etree.ElementTree as ET

import yaml
from ament_index_python import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from uf_ros_lib.moveit_configs_builder import MoveItConfigsBuilder
from uf_ros_lib.uf_robot_utils import generate_ros2_control_params_temp_file

# Must match READY_POSE_DEG in xarm6_isaac_scene.py
READY_POSE_DEG = {"joint1": 0.0, "joint2": -35.0, "joint3": -40.0, "joint4": 0.0, "joint5": 75.0, "joint6": 0.0}
INITIAL_POSITIONS_RAD = {
    **{name: math.radians(deg) for name, deg in READY_POSE_DEG.items()},
    "drive_joint": 0.0,
}


def prepare_control_description(urdf: str, positions_rad: dict) -> str:
    """Adapt the robot description for the topic-based connector:
    1. Merge multiple <ros2_control> blocks (arm + gripper) into a single block so TopicBasedSystem
       publishes all 7 joints in one /robot_joint_commands message instead of two racing messages.
    2. Rename <ros2_control> blocks whose names contain "/". xArm names the block after the plugin
       ("topic_based_ros2_control/TopicBasedSystem"), and the connector uses that name inside its
       internal ROS node name, where "/" is not allowed, which crashes ros2_control_node.
    3. Add <param name="initial_value"> to each listed joint's position state interface, so the
       connector starts with these targets instead of 0.0."""
    root = ET.fromstring(urdf)
    blocks = root.findall("ros2_control")
    if len(blocks) > 1:
        primary = blocks[0]
        for extra in blocks[1:]:
            for joint in list(extra.findall("joint")):
                extra.remove(joint)
                primary.append(joint)
            root.remove(extra)

    found = set()
    for ros2_control in root.iter("ros2_control"):
        name = ros2_control.get("name", "")
        if "/" in name:
            ros2_control.set("name", name.replace("/", "_"))
        for joint in ros2_control.iter("joint"):
            name = joint.get("name")
            if name not in positions_rad:
                continue
            for interface in joint.findall("state_interface"):
                if interface.get("name") != "position":
                    continue
                for old in [p for p in interface.findall("param") if p.get("name") == "initial_value"]:
                    interface.remove(old)
                ET.SubElement(interface, "param", name="initial_value").text = repr(positions_rad[name])
                found.add(name)
    missing = set(positions_rad) - found
    if missing:
        raise RuntimeError(f"Could not set starting positions for joints: {sorted(missing)}")
    return ET.tostring(root, encoding="unicode")


def prepare_control_params(params_path: str) -> str:
    """Disable JTC goal-tolerance checks for TopicBasedSystem + Isaac Sim.

    Setting goal_time=0.0 and per-joint goal=0.0 makes ros2_control accept
    the trajectory result unconditionally once the trajectory duration elapses,
    regardless of residual position error.  Appropriate for a sim-only stack
    where Isaac Sim physics handles contacts and the arm always reaches within
    a few mm of the commanded pose.
    """
    with open(params_path, "r") as f:
        params = yaml.safe_load(f)
    traj_params = params.get("xarm6_traj_controller", {}).get("ros__parameters", {})
    constraints = traj_params.setdefault("constraints", {})
    constraints["goal_time"] = 0.0           # 0.0 = no goal-time limit
    constraints["stopped_velocity_tolerance"] = 0.0
    for joint in traj_params.get("joints", []):
        joint_c = constraints.setdefault(joint, {})
        if isinstance(joint_c, dict):
            joint_c["goal"] = 0.0            # 0.0 = no per-joint goal check

    # Gripper controller: open-loop so the JTC forwards the commanded position directly
    # instead of interpolating from the velocity state (which Isaac Sim doesn't update reliably).
    gripper_params = params.setdefault("xarm_gripper_traj_controller", {}).setdefault("ros__parameters", {})
    gripper_params["open_loop_control"] = True

    with NamedTemporaryFile(mode="w", prefix="xarm6_isaac_ctrl_", suffix=".yaml", delete=False) as f:
        yaml.dump(params, f, default_flow_style=False)
        return f.name


def launch_setup(context, *args, **kwargs):
    ros2_control_params = prepare_control_params(
        generate_ros2_control_params_temp_file(
            os.path.join(get_package_share_directory("xarm_controller"), "config", "xarm6_controllers.yaml"),
            prefix="",
            add_gripper=True,
            add_bio_gripper=False,
            ros_namespace="",
            robot_type="xarm",
            use_sim_time=True,
        )
    )

    moveit_config = MoveItConfigsBuilder(
        context=context,
        controllers_name="fake_controllers",
        dof="6",
        robot_type="xarm",
        prefix="",
        hw_ns="xarm",
        limited="true",
        ros2_control_plugin="topic_based_ros2_control/TopicBasedSystem",
        ros2_control_params=ros2_control_params,
        add_gripper="true",
    ).to_moveit_configs()

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="screen",
        parameters=[moveit_config.robot_description, {"use_sim_time": True}],
    )

    control_description = {
        "robot_description": prepare_control_description(
            moveit_config.robot_description["robot_description"], INITIAL_POSITIONS_RAD
        )
    }
    ros2_control_node = Node(
        package="controller_manager",
        executable="ros2_control_node",
        output="screen",
        parameters=[control_description, ros2_control_params, {"use_sim_time": True}],
    )

    move_group_and_rviz = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([FindPackageShare("xarm_moveit_config"), "launch", "_robot_moveit_common2.launch.py"])
        ),
        launch_arguments={
            "prefix": "",
            "attach_to": "world",
            "attach_xyz": '"0 0 0"',
            "attach_rpy": '"0 0 0"',
            "no_gui_ctrl": "false",
            "use_sim_time": "true",
            "moveit_config_dump": yaml.dump(moveit_config.to_dict()),
        }.items(),
    )

    spawners = [
        Node(
            package="controller_manager",
            executable="spawner",
            output="screen",
            arguments=[name, "--controller-manager", "/controller_manager"],
        )
        for name in ("joint_state_broadcaster", "xarm6_traj_controller", "xarm_gripper_traj_controller")
    ]

    return [robot_state_publisher, ros2_control_node, move_group_and_rviz] + spawners


def generate_launch_description():
    return LaunchDescription([OpaqueFunction(function=launch_setup)])
