"""Switch the Isaac Sim scene to a robustness variant, or back to the baseline.

Run INSIDE Isaac Sim, with the scene open:
  1. Press Stop
  2. Window > Script Editor, paste this whole file, set VARIANT below, press Run (Ctrl+Enter)
  3. Press Play
Then run the matching experiments, e.g.  bash experiments/supervise.sh "variant grip_soft"
Set VARIANT = "baseline" and run it again to undo everything. Do not save the scene with a variant on.

Variants (the same labels as experiments/run_experiments.sh variant <label>):
  grip_soft   gripper drive_joint stiffness and max force x 0.5
  grip_stiff  gripper drive_joint stiffness and max force x 1.5
  cube3cm     3 cm block (run with spawn_height:=0.02)
  cube5cm     5 cm block (run with spawn_height:=0.03)
The baseline values are read from the scene the first time and kept on the prims, so running this
several times never compounds a change.
"""
import omni.usd
from pxr import Gf, Usd

VARIANT = "baseline"  # baseline, grip_soft, grip_stiff, cube3cm or cube5cm

ROBOT_PATH = "/xarm6"
CUBE_PATH = "/target_cube"
DRIVE_ATTRS = ("drive:angular:physics:stiffness", "drive:angular:physics:maxForce")
GRIP_FACTOR = {"grip_soft": 0.5, "grip_stiff": 1.5}
CUBE_SIZE = {"cube3cm": 0.03, "cube5cm": 0.05}

if VARIANT not in ("baseline", *GRIP_FACTOR, *CUBE_SIZE):
    raise ValueError(f"Unknown VARIANT {VARIANT!r}")

stage = omni.usd.get_context().get_stage()


def baseline(prim, attr_name):
    """The attribute's value before any variant, remembered in the prim's custom data."""
    key = "thesis_baseline:" + attr_name.replace(":", "_")
    value = prim.GetCustomDataByKey(key)
    if value is None:
        value = prim.GetAttribute(attr_name).Get()
        if value is None:
            raise RuntimeError(f"{prim.GetPath()} has no {attr_name}")
        prim.SetCustomDataByKey(key, value)
    return value


# Gripper drive
drive = next((p for p in Usd.PrimRange(stage.GetPrimAtPath(ROBOT_PATH)) if p.GetName() == "drive_joint"), None)
if drive is None:
    raise RuntimeError(f"No drive_joint under {ROBOT_PATH}")
factor = GRIP_FACTOR.get(VARIANT, 1.0)
for name in DRIVE_ATTRS:
    value = baseline(drive, name) * factor
    drive.GetAttribute(name).Set(value)
    print(f"{drive.GetPath()} {name} = {value:g}")

# Block size
cube = stage.GetPrimAtPath(CUBE_PATH)
if not cube.IsValid():
    raise RuntimeError(f"No block at {CUBE_PATH}")
scale = baseline(cube, "xformOp:scale")
size = CUBE_SIZE.get(VARIANT)
new_scale = Gf.Vec3d(size, size, size) if size else Gf.Vec3d(scale)
cube.GetAttribute("xformOp:scale").Set(type(scale)(new_scale))
print(f"{CUBE_PATH} scale = {tuple(new_scale)}")
print(f"Scene set to {VARIANT}. Press Play.")
