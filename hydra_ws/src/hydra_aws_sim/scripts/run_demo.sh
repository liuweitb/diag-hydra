#!/usr/bin/env bash
# Drive the robot through a list of goals in Gazebo (no Hydra) and record frames; used by
# `diag-attrib sim-demo`, which writes the demo world and the goal list.
#
# Usage: run_demo.sh <world.sdf> <waypoints.yaml> <frames_dir> [gui 0|1] [speed m/s] [max_minutes]
# Requires a sourced hydra_ws install. Exits when the driver logs "tour finished".
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
WORLD=$(realpath "$1"); WAYPOINTS=$(realpath "$2"); FRAMES=$3
GUI=${4:-1}; SPEED=${5:-0.6}; MAX_MIN=${6:-8}
[ "$GUI" = 1 ] && GUI=true || GUI=false
mkdir -p "$FRAMES"
CONSOLE="$FRAMES/launch_console.log"
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-$(( (RANDOM % 100) + 100 ))}
export GZ_PARTITION=${GZ_PARTITION:-hydra_demo_$$}

# source ROS and the workspace if the caller has not (set +u: the setup scripts read unset variables)
if ! ros2 pkg prefix hydra_aws_sim >/dev/null 2>&1; then
    set +u
    [ -f /opt/ros/jazzy/setup.bash ] && source /opt/ros/jazzy/setup.bash
    source "$HERE/../../../install/setup.bash" 2>/dev/null
    set -u
fi
if ! ros2 pkg prefix hydra_aws_sim >/dev/null 2>&1; then
    echo "hydra_aws_sim not found: build hydra_ws (colcon build) and source hydra_ws/install/setup.bash"; exit 3
fi

# plan on a map of THIS world: base map + every collision triangle a full-size robot could hit
AWS=$(ros2 pkg prefix aws_robomaker_small_house_world)/share/aws_robomaker_small_house_world
/usr/bin/python3 "$HERE/make_scene_map.py" "$WORLD" "$AWS/maps/turtlebot3_waffle_pi/map.yaml" "$AWS/models" \
    "$(dirname "$WORLD")/scene_map" || exit 1
MAP_YAML=$(dirname "$WORLD")/scene_map.yaml

echo "[run_demo] world=$WORLD gui=$GUI domain=$ROS_DOMAIN_ID"
setsid bash -c "
  ros2 launch hydra_aws_sim aws_small_house.launch.yaml gui:=$GUI rviz:=false run_hydra:=false \
      spin_at_waypoints:=false speed:=$SPEED world:='$WORLD' waypoints:='$WAYPOINTS' map_yaml:='$MAP_YAML' &
  ros2 run ros_gz_bridge parameter_bridge '/demo/overhead@sensor_msgs/msg/Image[gz.msgs.Image' \
      --ros-args -p use_sim_time:=true &
  /usr/bin/python3 '$HERE/record_frames.py' '$FRAMES' 3 &
  wait" > "$CONSOLE" 2>&1 &
PID=$!
PGID=$(ps -o pgid= "$PID" | tr -d ' ')

deadline=$(( $(date +%s) + MAX_MIN * 60 ))
status=timeout
while kill -0 "$PID" 2>/dev/null; do
    if grep -q "tour finished" "$CONSOLE"; then status=finished; break; fi
    if [ "$(date +%s)" -ge "$deadline" ]; then break; fi
    sleep 1
done
sleep 4   # a few frames of the robot standing at the last goal
echo "[run_demo] status: $status ($(ls "$FRAMES"/over_*.png 2>/dev/null | wc -l) frames)"
kill -INT -- "-$PGID" 2>/dev/null
for _ in $(seq 1 20); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
pkill -KILL -g "$PGID" 2>/dev/null || true
[ "$status" = finished ]
