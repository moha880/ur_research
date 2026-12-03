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

## Condition names

| Name | Meaning |
|---|---|
| `nominal` | No perturbation |
| `noise_<σ>cm` | Random perception error, σ per axis, single look |
| `iid<σ>cm_<strategy>` | Random error, with a recovery strategy |
| `bias<σ>cm_<strategy>` | Persistent error: one offset per trial, repeated on every look |
| `..._delay_500ms` | 500 ms wait before each action |

Strategies: `openloop` (no retry), `filter_only` (average 4 looks), `retries_only`, `adaptive`
(averaging + retries), `reobserve`, `expanding` (rings around the first estimate), `contact`
(contact-informed), `contact_rotate` (contact-informed plus a 90-degree probe).
A suffix after `__` marks a robustness variant, e.g. `bias3cm_contact__grip_soft`.

## Running the experiments

Start Isaac Sim (scene playing) and the MoveIt launch, then in a terminal where you ran `ros_env`:

```bash
git tag bench-v1                                   # once, after committing the code to freeze
bash experiments/run_experiments.sh list           # groups and rough durations
bash experiments/run_experiments.sh part2a         # e.g. persistent bias 1-3 cm, all strategies
```

Every strategy uses the same retry limit (6 retries = 7 grasp attempts). Each results file records
the switches that were on, the retry limit and the code version (`code_version`, with `+dirty` if
the package had uncommitted changes). Seeds that already have a complete run newer than the tag are
skipped, so an interrupted group can be restarted with the same command.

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

Add `--since YYYY-MM-DD` to either command to use only runs started on or after that date,
for example after freezing the code for the final experiments.

For each condition and seed the newest complete 10-trial run is used (or the newest partial
run if none is complete). Success rates have 95% Wilson intervals; strategies are compared
trial by trial with exact McNemar tests, Holm-corrected within each noise type.
