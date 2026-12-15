# ur_research

Robustness benchmark for autonomous pick-and-place on a simulated UFactory xArm 6
(Isaac Sim 5.1, ROS 2 Humble, MoveIt 2). The question: which recovery strategy works
when the robot's estimate of the block position is wrong, and does the answer depend
on whether the error is random (new on every look) or persistent (the same on every look)?

## Layout

| Path | Contents |
|---|---|
| `src/ur_thesis_control/` | ROS 2 package: pick-and-place node and benchmark runner |
| `src/xarm_ros2/` | UFactory's xArm ROS 2 driver (git submodule) |
| `sim/` | Isaac Sim side: `xarm6_isaac_scene.py` (builds the scene), `scenes/xarm6_v3.usd` (saved scene with the tuned gripper drive), `isaacsim_ros.sh` (starts Isaac Sim with its own ROS 2 libraries) |
| `results/` | One CSV per run, `<condition>_seed<N>_<YYYYMMDD>_<HHMMSS>.csv`, one row per trial |
| `results/excluded/` | Runs left out of the analysis, in a folder per reason; `results/manifest.csv` lists every file |
| `results/figures/`, `results/tables/` | Made by `analysis/analyze.py`; do not edit by hand |
| `results/plots/` | Earlier figures, kept for reference |
| `analysis/analyze.py` | Run selection, statistics and figures |

## Clone and build

```bash
git clone --recurse-submodules https://github.com/moha880/ur_research.git ~/thesis_ws
cd ~/thesis_ws
colcon build --symlink-install
```

## Scene physics (sim/scenes/xarm6_v3.usd)

| Item | Value |
|---|---|
| Block | 4 cm cube, 0.05 kg, static and dynamic friction 1.0, restitution 0 |
| Floor | friction 0.5, restitution 0.8 |
| Gripper `drive_joint` | stiffness 5.0, damping 0.5, max force 1.5 |
| Physics step | 1/60 s |

The `cube_mass_kg` (0.1) and `cube_friction` (0.5) columns in the results files are labels from
`config/benchmark_xarm6.yaml` and do not match the scene; quote the values above.

## Condition names

| Name | Meaning |
|---|---|
| `nominal` | No perturbation |
| `noise_<σ>cm` | Random perception error, σ per axis, single look |
| `iid<σ>cm_<strategy>` | Random error, with a recovery strategy |
| `bias<σ>cm_<strategy>` | Persistent error: one offset per trial, repeated on every look |
| `..._delay_500ms` | 500 ms wait before each action |

σ is the standard deviation of the error on each of x and y, so the distance error is larger:
on average about 1.25 σ (for example about 3.8 cm for `bias3cm`).

Strategies: `openloop` (no retry), `filter_only` (average 4 looks), `retries_only`, `adaptive`
(averaging + retries), `reobserve`, `expanding` (rings around the first estimate), `contact`
(contact-informed), `contact_rotate` (contact-informed plus a 90-degree probe).
A suffix after `__` marks a robustness variant, e.g. `bias3cm_contact__grip_soft`.

## Running the experiments

Start Isaac Sim with `bash sim/isaacsim_ros.sh`, open `sim/scenes/xarm6_v3.usd` (or build a new scene by
running `sim/xarm6_isaac_scene.py` in the Script Editor) and press Play. Then start the MoveIt launch (`ros2 launch ur_thesis_control xarm6_isaac.launch.py`) and, in a terminal where you ran `ros_env`:

```bash
git tag bench-v1                                   # once, after committing the code to freeze
bash experiments/run_experiments.sh list           # groups and rough durations
bash experiments/run_experiments.sh status         # what is done and left, per short session
bash experiments/supervise.sh bias4 bias5          # unattended: starts MoveIt, recovers from sim crashes
bash experiments/supervise.sh "variant grip_soft"  # robustness variant: first set the scene with sim/set_variant.py
bash experiments/run_experiments.sh bias3          # one short session: bias3, bias4, bias5, ablation, iid2, iid3, iid4
bash experiments/run_experiments.sh part2a         # e.g. persistent bias 1-3 cm, all strategies
```

Every strategy uses the same retry limit (6 retries = 7 grasp attempts). Each results file records
the switches that were on, the retry limit and the code version (`code_version`, with `+dirty` if
the package had uncommitted changes). Seeds that already have a complete run newer than the tag are
skipped, so an interrupted group can be restarted with the same command.

Search reach: with 6 retries the expanding ring only gets through its first six offsets (±2 cm in x and y,
then +4 cm and −4 cm in x). It never tries 4 cm in y, the diagonals or the 6 cm ring, which limits
`expanding`, and `contact` after an empty close, at larger biases.

Strategies under persistent bias: `openloop`, `reobserve`, `expanding`, `contact` (contact-informed:
a finger landing on the block shifts the next grasp along the closing axis) and `contact_rotate`
(as contact-informed, plus: when the fingers close on nothing, probe the same spot again with the
gripper turned 90 degrees, so an error across the closing axis can also produce a contact).

## Analysis

Needs `pandas` and `matplotlib` (`sudo apt install python3-pandas python3-matplotlib`).

```bash
python3 analysis/analyze.py select            # which runs are used, and why the rest are not
python3 analysis/analyze.py select --move     # move unused runs into results/excluded/<reason>/
python3 analysis/analyze.py figures           # regenerate results/figures and results/tables
```

By default both commands use only runs started after the `bench-v1` tag's commit, so runs from older
controller code are never mixed in. `--since YYYY-MM-DD` picks another start date and `--since all` uses
every run. `select --move` leaves runs from before the cutoff in place. `figures` deletes the old figure
files first, so a figure with no data in the selection does not linger.

For each condition and seed the newest complete 10-trial run is used (or the newest partial
run if none is complete). Success rates have 95% Wilson intervals; strategies are compared
trial by trial with exact McNemar tests, Holm-corrected within each noise type.
