#!/usr/bin/env bash
# Run experiment sessions unattended and recover from simulator crashes.
#
#   bash experiments/supervise.sh bias4                 # one session
#   bash experiments/supervise.sh bias4 bias5 ablation  # several, one after the other
#   bash experiments/supervise.sh "variant grip_soft"   # a variant (set the scene first: sim/set_variant.py)
#   bash experiments/supervise.sh "variant cube3cm spawn_height:=0.02"
#
# Needs Isaac Sim open with the scene loaded (it may be playing or stopped). This script starts
# MoveIt itself. When a session stops early (physics blew up, a controller crashed, MoveIt hung),
# it stops MoveIt, resets the simulation (Stop, then Play), starts MoveIt again and resumes the
# session; run_experiments.sh skips the seeds that are already complete. It gives up after
# MAX_RECOVERIES recoveries in a row without progress.
# Logs: ~/thesis_ws/log/campaign/  (supervise_*.log, moveit_*.log, <session>_*.log)
set -u
REPO=$(cd "$(dirname "$0")/.." && pwd)
LOGS=$REPO/log/campaign
MAX_RECOVERIES=${MAX_RECOVERIES:-3}
mkdir -p "$LOGS"
[ $# -gt 0 ] || { echo "Usage: bash experiments/supervise.sh <session> [<session> ...]   (see run_experiments.sh list)"; exit 1; }

set +u
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash && source "$REPO/install/setup.bash"
set -u

log() { echo "[supervise $(date +%H:%M:%S)] $*"; }
MOVEIT_PID=""

stop_moveit() {
  pkill -INT -f "ros2 launch ur_thesis_control xarm6_isaac.launch.py" 2>/dev/null
  sleep 8
  pkill -KILL -f "xarm6_isaac.launch.py|move_group|ros2_control_node|rviz2 -d .*moveit.rviz" 2>/dev/null
  sleep 2
}

sim_state() {  # prints the simulation state number (1 = playing), or nothing
  timeout 30 ros2 service call /get_simulation_state simulation_interfaces/srv/GetSimulationState 2>/dev/null \
    | grep -o "SimulationState(state=[0-9]*" | grep -o "[0-9]*$"
}

set_sim_state() {  # set_sim_state <0 stopped | 1 playing>
  timeout 30 ros2 service call /set_simulation_state simulation_interfaces/srv/SetSimulationState \
    "{state: {state: $1}}" > /dev/null 2>&1
}

reset_sim() {
  log "Resetting the simulation (Stop, then Play)."
  set_sim_state 0; sleep 3
  set_sim_state 1; sleep 5
  [ "$(sim_state)" = "1" ]
}

start_moveit() {
  local f=$LOGS/moveit_$(date +%Y%m%d_%H%M%S).log
  log "Starting MoveIt (log: $f)."
  setsid ros2 launch ur_thesis_control xarm6_isaac.launch.py > "$f" 2>&1 < /dev/null &
  MOVEIT_PID=$!
  for _ in $(seq 1 30); do
    if grep -q "You can start planning now" "$f" && [ "$(grep -c 'Configured and activated' "$f")" -ge 3 ]; then
      sleep 3; return 0
    fi
    sleep 3
  done
  log "MoveIt did not come up within 90 s."
  return 1
}

moveit_running() { pgrep -f move_group > /dev/null && pgrep -f ros2_control_node > /dev/null; }

complete_count() { bash "$REPO/experiments/run_experiments.sh" status 2>/dev/null | grep -c "5/5 seeds done"; }

cleanup() { log "Stopping."; stop_moveit; exit 130; }
trap cleanup INT TERM

if [ "$(sim_state)" != "1" ]; then
  log "Isaac Sim is not playing; pressing Play."
  set_sim_state 1; sleep 5
  [ "$(sim_state)" = "1" ] || { log "Isaac Sim is not reachable. Open it with the scene loaded, then try again."; exit 1; }
fi
moveit_running || start_moveit || { stop_moveit; reset_sim && start_moveit; } || { log "Could not start MoveIt."; exit 1; }

for session in "$@"; do
  failures=0
  while :; do
    before=$(complete_count)
    name=${session// /_}
    f=$LOGS/${name%%_spawn_height*}_$(date +%Y%m%d_%H%M%S).log
    log "Session $session (log: $f)."
    # shellcheck disable=SC2086  # a session can be several words, e.g. "variant grip_soft"
    bash "$REPO/experiments/run_experiments.sh" $session > "$f" 2>&1 < /dev/null
    code=$?
    if [ $code -eq 0 ]; then
      log "Session $session finished."
      break
    fi
    [ $code -eq 130 ] && { log "Session stopped by hand."; stop_moveit; exit 130; }
    [ "$(complete_count)" -gt "$before" ] && failures=0
    failures=$((failures + 1))
    log "Session $session stopped early (exit $code); recovery $failures of $MAX_RECOVERIES."
    tail -3 "$f" | sed 's/^/    /'
    if [ $failures -gt "$MAX_RECOVERIES" ]; then
      log "Giving up on $session: it keeps failing. Check Isaac Sim and the logs in $LOGS."
      stop_moveit; exit 1
    fi
    stop_moveit
    reset_sim || { log "Isaac Sim does not respond to Stop/Play. Restart it, then run this again."; exit 1; }
    start_moveit || { log "Could not restart MoveIt."; exit 1; }
  done
done
log "All sessions finished: $*"
bash "$REPO/experiments/run_experiments.sh" status | tail -1
