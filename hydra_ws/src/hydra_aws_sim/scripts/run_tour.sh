#!/usr/bin/env bash
# Run one headless tour and shut Hydra down cleanly (SIGINT) once the driver logs "tour finished".
#
# Usage: run_tour.sh <world.sdf> <log_path> [max_minutes]
# If a map.yaml sits next to the world (written by `diag-scene build` for scene variants, with the
# furniture at its variant position), the tour driver plans on it instead of the AWS lidar map.
# Requires a sourced hydra_ws install. Each run gets its own ROS_DOMAIN_ID / GZ_PARTITION so a
# stray sim from an earlier run cannot pollute the topics.
set -u
WORLD=$(realpath "$1")
LOG_PATH=$2
MAX_MIN=${3:-15}

mkdir -p "$LOG_PATH"
CONSOLE="$LOG_PATH/launch_console.log"
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-$(( (RANDOM % 100) + 100 ))}
export GZ_PARTITION=${GZ_PARTITION:-hydra_batch_$$}

# On WSL2 the GPU is only reachable through the WSLg display, so render through it instead of EGL devices
# (override with GZ_HEADLESS_RENDERING=true|false)
if [ -z "${GZ_HEADLESS_RENDERING:-}" ]; then
    grep -qi microsoft /proc/version 2>/dev/null && GZ_HEADLESS_RENDERING=false || GZ_HEADLESS_RENDERING=true
fi

MAP_ARG=()
[ -f "$(dirname "$WORLD")/map.yaml" ] && MAP_ARG=(map_yaml:="$(dirname "$WORLD")/map.yaml")

echo "[run_tour] world=$WORLD log=$LOG_PATH domain=$ROS_DOMAIN_ID partition=$GZ_PARTITION headless_rendering=$GZ_HEADLESS_RENDERING ${MAP_ARG[*]:-}"
setsid ros2 launch hydra_aws_sim aws_small_house.launch.py \
    rviz:=false gui:=false headless_rendering:=$GZ_HEADLESS_RENDERING \
    world:="$WORLD" log_path:="$LOG_PATH" "${MAP_ARG[@]}" > "$CONSOLE" 2>&1 &
PID=$!
PGID=$(ps -o pgid= "$PID" | tr -d ' ')

deadline=$(( $(date +%s) + MAX_MIN * 60 ))
status=timeout
while kill -0 "$PID" 2>/dev/null; do
    if grep -q "tour finished" "$CONSOLE"; then status=finished; break; fi
    if [ "$(date +%s)" -ge "$deadline" ]; then break; fi
    sleep 2
done

sleep 3  # let the last frames reach the backend
echo "[run_tour] tour status: $status; sending SIGINT"
kill -INT -- "-$PGID" 2>/dev/null
for _ in $(seq 1 60); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
if kill -0 "$PID" 2>/dev/null; then
    echo "[run_tour] still alive after 60 s, sending SIGTERM"
    kill -TERM -- "-$PGID" 2>/dev/null; sleep 5
fi
pkill -KILL -g "$PGID" 2>/dev/null || true

if [ -f "$LOG_PATH/backend/dsg.json" ]; then
    echo "[run_tour] OK: $LOG_PATH/backend/dsg.json"
    [ "$status" = finished ] || exit 2
else
    echo "[run_tour] FAILED: no dsg.json (see $CONSOLE)"; exit 1
fi
