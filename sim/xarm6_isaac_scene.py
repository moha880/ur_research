"""Build the xArm 6 + xArm Gripper pick-and-place scene in Isaac Sim 5.1 and connect it to ROS 2.

Run INSIDE Isaac Sim (started with isaacsim_ros.sh):
  1. File > New
  2. Window > Script Editor, paste this whole file, press Run (Ctrl+Enter)
  3. File > Save As (so next time you just open the saved scene)
  4. Press Play

ROS 2 topics this scene provides (they match xarm6_isaac.launch.py):
  /robot_joint_states    Isaac -> ROS   arm and gripper joint positions
  /robot_joint_commands  ROS -> Isaac   joint targets from ros2_control
  /clock                 Isaac -> ROS   simulation time
  /tf                    Isaac -> ROS   world -> target_cube
"""
import numpy as np
import omni.graph.core as og
import omni.usd
import usdrt.Sdf
from isaacsim.core.api import PhysicsContext
from isaacsim.core.api.materials import PhysicsMaterial
from isaacsim.core.api.objects import DynamicCuboid, GroundPlane
from isaacsim.core.utils.stage import add_reference_to_stage
from isaacsim.storage.native import get_assets_root_path
from pxr import Sdf, UsdLux

ROBOT_PATH = "/xarm6"
CUBE_PATH = "/target_cube"  # the ROS frame name becomes "target_cube"
GRAPH_PATH = "/ROS_Graph"
ARTICULATION_ROOT = ROBOT_PATH + "/root_joint"  # where this asset marks the start of the joint chain
CUBE_SIZE = 0.04  # metres; the xArm Gripper opens to about 8.5 cm
CUBE_SPAWN = (0.35, 0.0, CUBE_SIZE / 2.0 + 0.005)  # 35 cm in front of the base; it drops onto the floor

# Safe starting pose in degrees: gripper pointing down about 25 cm above the floor.
# Do NOT start at all-zero joints: with the gripper fitted, the fingertips would be
# 6 cm below the robot's base, i.e. inside the floor.
READY_POSE_DEG = {"joint1": 0.0, "joint2": -35.0, "joint3": -40.0, "joint4": 0.0, "joint5": 75.0, "joint6": 0.0}


def set_float(prim, name, value):
    attr = prim.GetAttribute(name)
    if not attr:
        attr = prim.CreateAttribute(name, Sdf.ValueTypeNames.Float)
    attr.Set(float(value))


stage = omni.usd.get_context().get_stage()
assets_root = get_assets_root_path()
if assets_root is None:
    raise RuntimeError("Isaac Sim assets not found. Check your internet connection and SSL_CERT_FILE in isaacsim_ros.sh.")

# 1. Physics, floor and light
PhysicsContext(physics_dt=1.0 / 60.0)
GroundPlane(prim_path="/World/GroundPlane", z_position=0.0)
if not stage.GetPrimAtPath("/World/DomeLight").IsValid():
    UsdLux.DomeLight.Define(stage, "/World/DomeLight").CreateIntensityAttr(1000.0)

# 2. Robot: xArm 6 with the xArm Gripper, base at the world origin
if stage.GetPrimAtPath(ROBOT_PATH).IsValid():
    stage.RemovePrim(ROBOT_PATH)
robot = add_reference_to_stage(usd_path=assets_root + "/Isaac/Robots/Ufactory/xarm6/xarm6.usd", prim_path=ROBOT_PATH)
robot.GetVariantSet("Variant_Set").SetVariantSelection("xarm_gripper")
robot.GetVariantSet("Physics").SetVariantSelection("PhysX")

for joint, degrees in READY_POSE_DEG.items():
    joint_prim = stage.GetPrimAtPath(f"{ROBOT_PATH}/joints/{joint}")
    if not joint_prim.IsValid():
        raise RuntimeError(f"Joint {joint} not found under {ROBOT_PATH}/joints")
    set_float(joint_prim, "state:angular:physics:position", degrees)  # where the joint starts
    set_float(joint_prim, "drive:angular:physics:targetPosition", degrees)  # where its motor holds it
print(f"xArm 6 + gripper loaded at {ROBOT_PATH}, starting in the ready pose")

# 3. The block, with grippy material so it doesn't slip out of the fingers
if stage.GetPrimAtPath(CUBE_PATH).IsValid():
    stage.RemovePrim(CUBE_PATH)
cube_material = PhysicsMaterial(
    prim_path="/World/PhysicsMaterials/cube", static_friction=1.0, dynamic_friction=1.0, restitution=0.0
)
DynamicCuboid(
    prim_path=CUBE_PATH,
    name="target_cube",
    position=np.array(CUBE_SPAWN),
    scale=np.array([CUBE_SIZE] * 3),
    color=np.array([1.0, 0.2, 0.2]),
    mass=0.05,
    physics_material=cube_material,
)
print(f"Block spawned at {CUBE_SPAWN}")

# 4. ROS 2 bridge: clock, joint states out, joint commands in, block pose on /tf
# If the graph already exists (script run a second time), keep it: deleting and rebuilding
# a graph in the same step can leave no graph at all. To rebuild it, delete ROS_Graph in
# the Stage panel first, then run this script again.
existing_graph = og.get_graph_by_path(GRAPH_PATH)
if existing_graph is not None and existing_graph.is_valid():
    print(f"ROS 2 graph already exists at {GRAPH_PATH}; keeping it.")
else:
    og.Controller.edit(
        {"graph_path": GRAPH_PATH, "evaluator_name": "execution"},
        {
            og.Controller.Keys.CREATE_NODES: [
                ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
                ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                ("Context", "isaacsim.ros2.bridge.ROS2Context"),
                ("PublishClock", "isaacsim.ros2.bridge.ROS2PublishClock"),
                ("PublishJointState", "isaacsim.ros2.bridge.ROS2PublishJointState"),
                ("SubscribeJointState", "isaacsim.ros2.bridge.ROS2SubscribeJointState"),
                ("ArticulationController", "isaacsim.core.nodes.IsaacArticulationController"),
                ("PublishTF", "isaacsim.ros2.bridge.ROS2PublishTransformTree"),
            ],
            og.Controller.Keys.CONNECT: [
                ("OnPlaybackTick.outputs:tick", "PublishClock.inputs:execIn"),
                ("OnPlaybackTick.outputs:tick", "PublishJointState.inputs:execIn"),
                ("OnPlaybackTick.outputs:tick", "SubscribeJointState.inputs:execIn"),
                ("OnPlaybackTick.outputs:tick", "ArticulationController.inputs:execIn"),
                ("OnPlaybackTick.outputs:tick", "PublishTF.inputs:execIn"),
                ("Context.outputs:context", "PublishClock.inputs:context"),
                ("Context.outputs:context", "PublishJointState.inputs:context"),
                ("Context.outputs:context", "SubscribeJointState.inputs:context"),
                ("Context.outputs:context", "PublishTF.inputs:context"),
                ("ReadSimTime.outputs:simulationTime", "PublishClock.inputs:timeStamp"),
                ("ReadSimTime.outputs:simulationTime", "PublishJointState.inputs:timeStamp"),
                ("ReadSimTime.outputs:simulationTime", "PublishTF.inputs:timeStamp"),
                ("SubscribeJointState.outputs:jointNames", "ArticulationController.inputs:jointNames"),
                ("SubscribeJointState.outputs:positionCommand", "ArticulationController.inputs:positionCommand"),
                ("SubscribeJointState.outputs:velocityCommand", "ArticulationController.inputs:velocityCommand"),
                ("SubscribeJointState.outputs:effortCommand", "ArticulationController.inputs:effortCommand"),
            ],
            og.Controller.Keys.SET_VALUES: [
                ("ArticulationController.inputs:robotPath", ARTICULATION_ROOT),
                ("PublishJointState.inputs:targetPrim", [usdrt.Sdf.Path(ARTICULATION_ROOT)]),
                ("PublishJointState.inputs:topicName", "robot_joint_states"),
                ("SubscribeJointState.inputs:topicName", "robot_joint_commands"),
                # The robot's base link is called "world" in this asset, matching the ROS "world" frame
                ("PublishTF.inputs:parentPrim", [usdrt.Sdf.Path(ROBOT_PATH + "/world")]),
                ("PublishTF.inputs:targetPrims", [usdrt.Sdf.Path(CUBE_PATH)]),
            ],
        },
    )
graph = og.get_graph_by_path(GRAPH_PATH)
if graph is None or not graph.is_valid():
    raise RuntimeError(f"No ROS 2 graph at {GRAPH_PATH}. Press Stop and run this script again.")
print(f"ROS 2 graph ready with {len(graph.get_nodes())} nodes. Save the scene (File > Save), then press Play.")
