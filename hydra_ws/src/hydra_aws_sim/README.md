# hydra_aws_sim

Runs [Hydra](https://github.com/MIT-SPARK/Hydra-ROS) in the
[AWS small house](https://github.com/aws-robotics/aws-robomaker-small-house-world) in Gazebo Harmonic
on ROS 2 Jazzy. A floating RGB-D + segmentation camera follows an A*-planned tour through every room
(spinning 360° at each of 12 waypoints), with ground-truth odometry and ground-truth semantic labels
(23 classes, defined in `hydra_aws_sim/labels.py`).

## Run

```bash
source /opt/ros/jazzy/setup.bash && source hydra_ws/install/setup.bash

ros2 launch hydra_aws_sim aws_small_house.launch.py              # Gazebo (headless) + Hydra + RViz
ros2 launch hydra_aws_sim aws_small_house.launch.py world:=$PWD/dataset/scenes/v003/world.sdf \
    map_yaml:=$PWD/dataset/scenes/v003/map.yaml                  # a scene variant (absolute paths)

hydra_ws/src/hydra_aws_sim/scripts/run_variants.sh dataset/scenes/v0{00,01}   # batch, no GUI (--force rebuilds)
```

The tour takes ~6 min and logs `tour finished`. **Stop with Ctrl-C**: Hydra only saves on a clean
shutdown. Output goes to `~/.hydra/aws_small_house` (or `log_path:=`), mainly `backend/dsg.json`.

Useful launch arguments: `gui:=true` (Gazebo GUI), `rviz:=false`, `run_hydra:=false`,
`drive:=false` (drive manually on `/rig/cmd_vel`), `waypoints:=<yaml>`, `speed:=0.35`.

To just view a world: `gui:=true run_hydra:=false drive:=false rviz:=false`.

## Result on the unmodified house

Hydra detects 44 of 66 objects, all correct (missed: mostly small decorations and ceiling lights).
Room segmentation is unreliable: the living room, gym and kitchen are always merged into one room.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `package 'gazebo_ros' not found` | Apply the AWS CMakeLists patch from the root README |
| `libconfig_utilities.so: cannot open shared object file` | Re-run `colcon build` until it succeeds, then re-source |
| No output in `~/.hydra/...` | Stop with Ctrl-C / SIGINT, not SIGKILL |
| `TF_OLD_DATA` warnings | Kill leftover `gz sim` / `parameter_bridge` processes |
| `Failed to load a world` / invalid inertia | Use this package's launch file (it sets `GZ_SIM_RESOURCE_PATH`) |
| `Could not resolve file .../photos/*.jpg` | Harmless |
