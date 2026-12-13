#!/usr/bin/env bash
# Run the benchmark conditions for the paper: one 10-trial run per seed (seeds 0-4) per condition.
#
# Before starting:
#   1. Isaac Sim is playing the scene and the MoveIt launch is running (as for any benchmark run).
#   2. The code is committed and tagged:  git tag bench-v1
#      Results files older than the tagged commit are ignored, so old runs never count as done.
#   3. In this terminal you ran:  ros_env
#
# Usage:
#   bash experiments/run_experiments.sh list                 # show the groups and rough durations
#   bash experiments/run_experiments.sh status               # what is done and what is left, per session
#   bash experiments/run_experiments.sh bias3                # one short session (1-4 h)
#   bash experiments/run_experiments.sh part2a               # one group
#   bash experiments/run_experiments.sh part1 ablation       # several groups, one after the other
#   bash experiments/run_experiments.sh variant grip_soft    # after changing the scene by hand
#   bash experiments/run_experiments.sh variant cube3cm spawn_height:=0.02
#
# A seed that already has a complete results file (newer than the tag) is skipped, so you can stop
# with Ctrl+C at any time and start the same command again later to continue where it stopped.
# Settings you can override:  SEEDS="0 1" TRIALS=10 RETRIES=6 LEVELS="2 3" TAG=bench-v1 SINCE=20261210_090000
set -u
# Ctrl+C stops the whole session, not just the run in progress (ros2 launch swallows the signal)
trap 'echo; echo "Stopped by Ctrl+C. Run the same command again to continue."; exit 130' INT

TAG=${TAG:-bench-v1}
SEEDS=${SEEDS:-"0 1 2 3 4"}
TRIALS=${TRIALS:-10}
RETRIES=${RETRIES:-6}   # the same retry limit for every strategy: 6 retries = 7 grasp attempts
RESULTS=${RESULTS:-$HOME/thesis_ws/results}
REPO=$(cd "$(dirname "$0")/.." && pwd)
RETRY_FLAGS="enable_grasp_check:=true enable_retries:=true enable_slip_check:=true"

usage() {
  cat <<'EOF'
Short sessions (run one at a time, in any order; "status" shows what is left):
  bias1 ... bias5   Persistent bias at that level: no retry, re-observe, expanding, contact, contact + rotate
  iid2, iid3, iid4  Random noise at that level: single look, averaging only, retries only, averaging + retries
  ablation          Persistent bias, 3 cm: averaging only, retries only, averaging + retries

Larger groups (times are rough, from your earlier runs, including the robot's reset between trials):
  part1      Random noise, 2/3/4 cm: single look, averaging only, retries only, averaging + retries   ~5 h
  part2a     Persistent bias, 1/2/3 cm: no retry, re-observe, expanding, contact, contact + rotate     ~8 h
  part2b     Persistent bias, 4/5 cm: the same five strategies                                         ~8 h
  ablation   Persistent bias, 3 cm: averaging only, retries only, averaging + retries                ~1.5 h
  variant <label> [launch args]
             Persistent bias at LEVELS (default 3 cm): no retry, expanding, contact, contact + rotate,
             saved as e.g. bias3cm_contact__<label>. Change the scene in Isaac Sim first.     ~2.5 h each
             Gripper check:  variant grip_soft   /  variant grip_stiff   (drive_joint at 0.5x / 1.5x)
             Other cubes:    variant cube3cm spawn_height:=0.02   /  variant cube5cm spawn_height:=0.03
EOF
}

since_stamp() {
  if [ -n "${SINCE:-}" ]; then echo "$SINCE"; return; fi
  git -C "$REPO" log -1 --format=%cd --date=format:%Y%m%d_%H%M%S "$TAG" 2>/dev/null
}

is_complete() {  # is_complete <condition> <seed>: a full run newer than the tag, with no reset failures
  local f stamp rows
  for f in "$RESULTS/${1}_seed${2}_"*.csv; do
    [ -e "$f" ] || continue
    stamp=${f%.csv}
    stamp=${stamp: -15}
    [[ "$stamp" < "$SINCE_STAMP" ]] && continue
    rows=$(( $(wc -l < "$f") - 1 ))
    if [ "$rows" -ge "$TRIALS" ] && ! grep -q ",reset_" "$f"; then
      return 0
    fi
  done
  return 1
}

run() {  # run <condition> <launch arguments...>
  local cond=$1 seed latest rows resets started stamp
  shift
  if [ -n "${STATUS_ONLY:-}" ]; then  # count instead of running
    local done_seeds=0 total=0 minutes
    for seed in $SEEDS; do
      total=$((total + 1))
      is_complete "$cond" "$seed" && done_seeds=$((done_seeds + 1))
    done
    case $cond in *openloop*) minutes=6 ;; *filter_only*) minutes=7 ;; *) minutes=12 ;; esac
    LEFT_MIN=$((LEFT_MIN + (total - done_seeds) * minutes))
    printf "    %-26s %d/%d seeds done\n" "$cond" "$done_seeds" "$total"
    return
  fi
  for seed in $SEEDS; do
    if is_complete "$cond" "$seed"; then
      echo "[skip] $cond seed $seed: complete run already exists"
      continue
    fi
    echo "[run]  $cond seed $seed   ($(date +%H:%M))"
    started=$(date +%Y%m%d_%H%M%S)
    ros2 launch ur_thesis_control benchmark.launch.py condition:="$cond" seed:="$seed" trials:="$TRIALS" \
      max_grasp_retries:="$RETRIES" "$@" < /dev/null
    latest=$(ls -t "$RESULTS/${cond}_seed${seed}_"*.csv 2>/dev/null | head -1)
    stamp=${latest%.csv}
    stamp=${stamp: -15}
    if [ -z "$latest" ] || [[ "$stamp" < "$started" ]]; then  # an older file does not count
      echo "No results file was written for $cond seed $seed. Is Isaac Sim playing and MoveIt running? Stopping."
      exit 1
    fi
    rows=$(( $(wc -l < "$latest") - 1 ))
    resets=$(grep -c ",reset_" "$latest" || true)
    if [ "$rows" -gt 0 ] && [ "$resets" -eq "$rows" ]; then
      echo "Every trial in $(basename "$latest") failed while resetting the robot or block."
      echo "Isaac Sim or MoveIt has probably stopped. Restart them, then run the same command again. Stopping."
      exit 1
    fi
  done
}

bias_strategies() {  # bias_strategies <sigma_cm> <suffix> <strategies...> -- <extra launch args...>
  local s=$1 suffix=$2 common strategy
  shift 2
  common="perception_noise_mode:=bias_jitter perception_noise_std:=0.0$s"
  local strategies=()
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do strategies+=("$1"); shift; done
  [ $# -gt 0 ] && shift
  for strategy in "${strategies[@]}"; do
    case $strategy in
      openloop)       run "bias${s}cm_openloop${suffix}" $common "$@" ;;
      reobserve)      run "bias${s}cm_reobserve${suffix}" $common $RETRY_FLAGS retry_strategy:=reobserve "$@" ;;
      expanding)      run "bias${s}cm_expanding${suffix}" $common $RETRY_FLAGS retry_strategy:=expanding "$@" ;;
      contact)        run "bias${s}cm_contact${suffix}" $common $RETRY_FLAGS retry_strategy:=contact_informed "$@" ;;
      contact_rotate) run "bias${s}cm_contact_rotate${suffix}" $common $RETRY_FLAGS retry_strategy:=contact_rotate "$@" ;;
    esac
  done
}

part1() {
  local s
  for s in 2 3 4; do iid_level "$s"; done
}

part2() {
  local s
  for s in "$@"; do
    bias_strategies "$s" "" openloop reobserve expanding contact contact_rotate --
  done
}

iid_level() {  # iid_level <sigma_cm>
  local s=$1 common="perception_noise_mode:=iid perception_noise_std:=0.0$1"
  run "iid${s}cm_openloop" $common
  run "iid${s}cm_filter_only" $common enable_filtering:=true
  run "iid${s}cm_retries_only" $common $RETRY_FLAGS retry_strategy:=contact_informed
  run "iid${s}cm_adaptive" $common enable_filtering:=true $RETRY_FLAGS retry_strategy:=contact_informed
}

ablation() {
  local common="perception_noise_mode:=bias_jitter perception_noise_std:=0.03"
  run bias3cm_filter_only $common enable_filtering:=true
  run bias3cm_retries_only $common $RETRY_FLAGS retry_strategy:=contact_informed
  run bias3cm_adaptive $common enable_filtering:=true $RETRY_FLAGS retry_strategy:=contact_informed
}

variant() {  # variant <label> [extra launch args...]
  local label=$1 s
  shift
  if ! [[ "$label" =~ ^[A-Za-z0-9][A-Za-z0-9_]*$ ]]; then
    echo "Use letters, digits and _ for the variant label (got '$label')."
    exit 1
  fi
  for s in ${LEVELS:-3}; do
    bias_strategies "$s" "__$label" openloop expanding contact contact_rotate -- "$@"
  done
}

# ---------------------------------------------------------------- main
if [ $# -eq 0 ] || [ "$1" = "list" ] || [ "$1" = "-h" ] || [ "$1" = "--help" ]; then
  usage
  exit 0
fi
if [ "$1" = "status" ]; then
  SINCE_STAMP=$(since_stamp)
  [ -n "$SINCE_STAMP" ] || { echo "No '$TAG' tag (or set SINCE=YYYYMMDD_HHMMSS)."; exit 1; }
  STATUS_ONLY=1
  ALL_MIN=0
  for session in bias1 bias2 bias3 bias4 bias5 ablation iid2 iid3 iid4; do
    LEFT_MIN=0
    echo "$session:"
    case $session in
      bias*) part2 "${session#bias}" ;;
      iid*) iid_level "${session#iid}" ;;
      ablation) ablation ;;
    esac
    if [ "$LEFT_MIN" -eq 0 ]; then echo "    -> done"; else echo "    -> about $(( (LEFT_MIN + 30) / 60 )) h left (rough)"; fi
    ALL_MIN=$((ALL_MIN + LEFT_MIN))
  done
  echo "All sessions: about $(( (ALL_MIN + 30) / 60 )) h left (rough)."
  exit 0
fi
command -v ros2 > /dev/null || { echo "ros2 not found: run ros_env in this terminal first."; exit 1; }
ros2 pkg prefix ur_thesis_control > /dev/null 2>&1 || {
  echo "ur_thesis_control isn't built: cd ~/thesis_ws && colcon build --symlink-install, then ros_env again."
  exit 1
}
SINCE_STAMP=$(since_stamp)
if [ -z "$SINCE_STAMP" ]; then
  echo "No '$TAG' tag. Commit the code, then tag it:  git tag $TAG   (or set SINCE=YYYYMMDD_HHMMSS)"
  exit 1
fi
if [ -n "$(git -C "$REPO" status --porcelain -- src/ur_thesis_control)" ]; then
  echo "Warning: src/ur_thesis_control has uncommitted changes; the results files will say +dirty."
fi
echo "Counting runs started after $SINCE_STAMP as done. Results go to $RESULTS."

while [ $# -gt 0 ]; do
  group=$1
  shift
  case $group in
    part1) part1 ;;
    bias[1-5]) part2 "${group#bias}" ;;
    iid[2-4]) iid_level "${group#iid}" ;;
    part2a) part2 1 2 3 ;;
    part2b) part2 4 5 ;;
    ablation) ablation ;;
    variant)
      [ $# -gt 0 ] || { echo "variant needs a label, e.g. variant grip_soft"; exit 1; }
      variant "$@"
      break ;;
    *) echo "Unknown group '$group'."; usage; exit 1 ;;
  esac
done

since_date=$(echo "$SINCE_STAMP" | sed -E 's/^([0-9]{4})([0-9]{2})([0-9]{2})_([0-9]{2})([0-9]{2})([0-9]{2})$/\1-\2-\3 \4:\5:\6/')
echo "Finished. Next:  python3 analysis/analyze.py figures --since \"$since_date\""
