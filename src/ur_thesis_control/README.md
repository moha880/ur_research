# ur_thesis_control

Pick-and-place, recovery strategies and benchmark runner for a simulated UFactory xArm 6
(Isaac Sim 5.1, ROS 2 Humble, MoveIt 2). See the README at the repository root for the experiments.

The package started as a UR5e trajectory demo; `send_trajectory` and `config/waypoints.yaml` are left
from that and are not used by the benchmark.

## Build

```bash
cd ~/thesis_ws
colcon build --symlink-install
source install/setup.bash
```

## Run

Start the UR driver first (fake hardware shown):

```bash
ros2 launch ur_robot_driver ur_control.launch.py ur_type:=ur5e robot_ip:=yyy.yyy.yyy.yyy \
  use_fake_hardware:=true initial_joint_controller:=joint_trajectory_controller
```

Then, in a second terminal:

```bash
ros2 launch ur_thesis_control send_trajectory.launch.py
```

For URSim or a real robot:

```bash
ros2 launch ur_thesis_control send_trajectory.launch.py controller:=scaled_joint_trajectory_controller
```

Edit the motion in `config/waypoints.yaml`.

## Isaac Sim Pick-and-Place & Benchmark (xArm 6)

Start the Isaac Sim scene first and press **Play**, then launch MoveIt 2 + `ros2_control`:

```bash
ros2 launch ur_thesis_control xarm6_isaac.launch.py
```

Run a single pick-and-place trial:

```bash
ros2 launch ur_thesis_control pick_place.launch.py robot:=xarm6
```

Run the automated benchmark (outputs CSV results to `~/thesis_ws/results/`):

```bash
ros2 launch ur_thesis_control benchmark.launch.py trials:=10
ros2 launch ur_thesis_control benchmark.launch.py condition:=noise_2cm perception_noise_std:=0.02 trials:=10
```
