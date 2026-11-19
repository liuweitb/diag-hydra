# diag-hydra

Running [Hydra](https://github.com/MIT-SPARK/Hydra-ROS) (`hydra_ros`) on ROS 2 Jazzy.

This guide covers running it live in the
[AWS RoboMaker small house](https://github.com/aws-robotics/aws-robomaker-small-house-world),
simulated in **Gazebo Sim (Harmonic)**. A floating RGB-D camera tours the house, and Hydra
builds a 3D scene graph from it. The scene graph has five layers: mesh/objects, places,
rooms, building, and the agent trajectory.

Semantics come from ground truth: every model in the world is tagged with a class, and a
Gazebo segmentation camera renders those tags. No segmentation network is involved.


---

## 1. Prerequisites

- Ubuntu 24.04 + **ROS 2 Jazzy** (`/opt/ros/jazzy`)
- **Gazebo Sim 8 (Harmonic)** and the ROS bridge:
  ```bash
  sudo apt install ros-jazzy-ros-gz        # ros_gz_sim, ros_gz_bridge, gz-sim vendor packages
  ```
- Python packages used by the helper nodes and the analysis script:
  ```bash
  sudo apt install python3-numpy python3-scipy python3-pil python3-yaml python3-matplotlib
  ```
- A GPU is recommended, since the cameras are rendered with Ogre2. Tested on an RTX 4060 Laptop.
  The sim runs in real time at 10 Hz.

## 2. Get the code

```bash
git clone <this repo> diag-hydra && cd diag-hydra
git submodule update --init --recursive     # submodule URLs use SSH (git@github.com:...)
```

Workspace layout:

```
hydra_ws/src/
├── hydra, hydra_ros, spark_dsg, kimera_pgmo, ...   # Hydra and its dependencies (submodules)
├── aws_small_house/                                 # AWS small house world (submodule, ros2 branch)
└── hydra_aws_sim/                                   # this project: the glue between Gazebo and Hydra
```

### Patch the AWS world package (required on Jazzy)

`aws_small_house` targets the old Gazebo Classic. Its `CMakeLists.txt` requires `gazebo_ros`,
which doesn't exist on Jazzy, so the build fails. The package only installs files (models,
worlds, maps), so that dependency can safely be made optional:

```bash
cd hydra_ws/src/aws_small_house
sed -i 's/find_package(gazebo_ros REQUIRED)/find_package(gazebo_ros QUIET)/' CMakeLists.txt
sed -i 's/^ament_export_dependencies(gazebo_ros)$/if(gazebo_ros_FOUND)\n  ament_export_dependencies(gazebo_ros)\nendif()/' CMakeLists.txt
cd -
```

> This edit lives inside the submodule and is not committed. Re-apply it after
> `git submodule update` resets the submodule.

## 3. Build

```bash
cd hydra_ws
source /opt/ros/jazzy/setup.bash
colcon build                     # Release build (see colcon_defaults.yaml)
source install/setup.bash
```

> **Make sure the full build succeeds.** If any package fails partway through,
> `config_utilities` can be left with a broken setup file. `hydra_ros_node` then crashes with
> `libconfig_utilities.so: cannot open shared object file`. Fix it by running `colcon build`
> again until it finishes cleanly.

## 4. Run

```bash
cd hydra_ws && source install/setup.bash

ros2 launch hydra_aws_sim aws_small_house.launch.yaml                 # headless Gazebo + Hydra + RViz
ros2 launch hydra_aws_sim aws_small_house.launch.yaml gui:=true       # also open the Gazebo GUI
ros2 launch hydra_aws_sim aws_small_house.launch.yaml rviz:=false     # fully headless
```

What happens:

1. Gazebo loads the house, and the camera rig appears at (5.2, −1.0, 1.0) facing north.
2. After 5 s, `tour_driver` plans a collision-free path through 12 waypoints covering every
   room. It spins 360° at each waypoint.
3. Hydra builds the scene graph live. In RViz you can watch the mesh, objects, places, and rooms.
4. When the tour is done, the driver logs `tour finished`. This takes about 6 min.
5. **Press Ctrl-C.** On shutdown, Hydra writes its outputs (see §5). If the process is killed
   with SIGKILL instead, nothing is saved.

### Launch arguments

| Argument | Default | Description |
|---|---|---|
| `gui` | `false` | Show the Gazebo GUI (the sim always renders the cameras) |
| `rviz` | `true` | Start the Hydra visualizer and RViz |
| `run_hydra` | `true` | Set `false` to run just the sim, e.g. to debug sensors or record a bag |
| `drive` | `true` | Run the autonomous tour. Set `false` to drive manually (see below) |
| `spin_at_waypoints` | `true` | Rotate 360° at each waypoint for better coverage |
| `speed` | `0.35` | Linear speed (m/s) |
| `waypoints` | `config/tour_waypoints.yaml` | `(x, y)` waypoints in the world frame, visited in order |
| `world` | `worlds/small_house_hydra.sdf` | World file |
| `log_path` | `~/.hydra/aws_small_house` | Hydra output directory |

### Manual driving

With `drive:=false`, send body-frame velocities yourself:

```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r cmd_vel:=/rig/cmd_vel
```

The rig ignores gravity and has no collision shape, so it can pass through walls.
Avoid doing that, or Hydra will map the inside of the walls.

## 5. Outputs and analysis

Hydra writes the following to `log_path`:

```
backend/dsg.json              # final optimized scene graph (no mesh)
backend/dsg_with_mesh.json    # same, including the mesh
backend/mesh.ply              # reconstructed mesh
backend/trajectory.csv        # agent trajectory
frontend/...                  # frontend scene graph before optimization
timing/, timing_stats.csv     # per-module timing
hydra_config.yaml             # the full config Hydra actually used
```

Summarize and plot the result. This doesn't require the `spark_dsg` Python bindings:

```bash
cd hydra_ws
python3 src/hydra_aws_sim/scripts/summarize_dsg.py ~/.hydra/aws_small_house \
    src/hydra_aws_sim/worlds/small_house_hydra.sdf \
    src/aws_small_house/maps/turtlebot3_waffle_pi/map.yaml --plot dsg.png
```

The script prints node counts per layer and room positions. It also compares detected objects
with the ground-truth model positions from the world file, matched by label within 1 m.
The plot is a top-down view showing the trajectory, places colored by room, and objects
(matched vs. unmatched).

### Reference result (default settings, one full tour)

| Layer | Count |
|---|---|
| Buildings | 1 |
| Rooms | 3 |
| Places (GVD) | 240 |
| Surface places | 286 |
| Objects | 44 |
| Agent poses | 186 |

- **Objects:** all 44 detections match a ground-truth model (100% precision). They cover
  44 of the 66 object models (67% recall). Most misses are small paintings and decorations,
  ceiling chandeliers the camera never sees, and dining chairs that got merged into one cluster.
- **Rooms:** the west side splits into 2 rooms along the TV wall. The open-plan middle and east
  part of the house becomes a single room.

## 6. How it works

```
                    ┌──────────────────── Gazebo Sim (small_house_hydra.sdf) ───────────────────┐
                    │ 89 AWS models, each with a Label plugin    camera_rig (no gravity):        │
                    │                                              rgbd_camera   640x480 10 Hz   │
                    │                                              segmentation  640x480 10 Hz   │
                    │                                              VelocityControl, OdometryPub  │
                    └────────────────────────────────────┬──────────────────────────────────────┘
                                                         │ ros_gz_bridge (config/gz_bridge.yaml)
  /rig/rgb/image_raw, /rig/rgb/camera_info, /rig/depth/image_raw, /rig/semantic/labels_rgb, /rig/odom, /tf, /clock
                                                         │
          label_relay: rgb8 ─► mono8 ──► /rig/semantic/image_raw
          tour_driver: A* on the 2D map ──► /rig/cmd_vel
          static TF: map ─► odom (identity), base_link ─► camera_optical_frame
                                                         │
                                       hydra_ros_node (ClosedSetImageReceiver) ──► /hydra/backend/dsg, ~/.hydra/...
```

**TF tree:** `map → odom → base_link → camera_optical_frame`

- `odom → base_link` is ground truth from Gazebo's OdometryPublisher. Its `odom` frame is the
  Gazebo world frame, so there's no drift and `map → odom` is a static identity.
- The camera frame name comes from the `camera_info` header. Hydra looks up the
  `base_link → camera_optical_frame` transform through TF.

**Semantics:** `hydra_aws_sim/labels.py` is the single source of truth. It maps AWS model
names to 23 classes: floor, wall, ceiling, window, door, bed, sofa, chair, table, cabinet,
wardrobe, tv, lamp, painting, appliance, carpet, nightstand, trashcan, decoration, curtain,
desk, and fitness_equipment, plus `unknown`. It decides which classes become objects and
which become surface places (floor, carpet). The same mapping generates both the world's
Label plugins and `config/aws_small_house_label_space.yaml`.

**Hydra configuration** (`hydra_aws_sim/config/`):

| File | Purpose |
|---|---|
| `hydra_aws_small_house.yaml` | Pipeline config. Copied from `hydra/config/datasets/uhumans2.yaml` (indoor, 10 cm voxels) without the ZMQ room-label updater |
| `ros_input.yaml` | One camera input `left_cam`, `ClosedSetImageReceiver`, 0.1–5 m range, ROS extrinsics |
| `aws_small_house_label_space.yaml` | Label space generated from `labels.py` |
| `gz_bridge.yaml` | Gazebo ↔ ROS topic bridge |
| `tour_waypoints.yaml` | Tour waypoints |

The launch file includes `hydra_ros/launch/hydra.launch.yaml` and passes these configs in
through its `hydra_config_path`, `input_config_path`, and `labelspace_path` arguments.
Nothing in the Hydra submodules is modified.

## 7. Customizing

**Change the camera or start pose.** Regenerate the world from the upstream AWS world, then rebuild:

```bash
cd hydra_ws/src/hydra_aws_sim
python3 scripts/make_world.py ../aws_small_house/worlds/small_house.world worlds/small_house_hydra.sdf \
    --start 5.2 -1.0 1.0 1.5708 \
    --width 640 --height 480 --hfov 1.396 --rate 10
cd ../.. && colcon build --packages-select hydra_aws_sim
```

`--start` is `x y z yaw` in the world frame; `--hfov` is in radians.

**Change the classes.** Edit `hydra_aws_sim/labels.py`, then regenerate both the world (above)
and the label space:

```bash
cd hydra_ws/src/hydra_aws_sim && python3 - <<'EOF'
import sys; sys.path.insert(0, '.')
from hydra_aws_sim.labels import LABELS
L = ["---", f"total_semantic_labels: {len(LABELS)}", "dynamic_labels: []", "invalid_labels: []",
     f"object_labels: [{', '.join(str(i) for i, _, o, _ in LABELS if o)}]",
     f"surface_places_labels: [{', '.join(str(i) for i, _, _, s in LABELS if s)}]", "label_names:"]
L += [f"  - {{label: {i}, name: {n}}}" for i, n, _, _ in LABELS]
open('config/aws_small_house_label_space.yaml', 'w').write("\n".join(L) + "\n")
EOF
```

**Change the route.** Edit `config/tour_waypoints.yaml`, or pass `waypoints:=/path/to/file.yaml`.
Waypoints that fall inside obstacles are moved to the nearest free cell. Paths keep at least
0.45 m from anything in the 2D map (`clearance` parameter of `tour_driver`).

**Tune Hydra.** Edit `config/hydra_aws_small_house.yaml`. For example, the
`backend/update_functors/rooms/room_finder` dilation settings control how rooms get split.
You can also pass one-off overrides through `hydra.launch.yaml`'s `extra_yaml` argument.

## 8. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `package 'gazebo_ros' not found` while building `aws_robomaker_small_house_world` | The AWS patch from §2 is missing |
| `hydra_ros_node: libconfig_utilities.so: cannot open shared object file` | A previous `colcon build` aborted partway. Run a full `colcon build` until it succeeds, then re-source |
| `A link named link has invalid inertia` / `Failed to load a world` | `GZ_SIM_RESOURCE_PATH` is missing `hydra_aws_sim/models`, which holds the fixed ShoeRack model. Use the provided launch file |
| Semantic image is all zeros | The world was generated by an old `make_world.py`. The Label plugin must sit inside each `<include>`. Regenerate the world |
| Hydra logs many `TF_OLD_DATA` / "arrived out of order" warnings | Another sim is publishing on the same topics, usually one left over from an earlier run. Kill stray `gz sim` / `parameter_bridge` processes, or give each run its own `ROS_DOMAIN_ID` **and** `GZ_PARTITION` |
| No output in `~/.hydra/aws_small_house` | Hydra only saves on a clean shutdown. Stop with Ctrl-C or SIGINT (e.g. `timeout -s INT ...`), not SIGKILL |
| `Could not resolve file ../../../../photos/*.jpg` | Harmless. Upstream texture paths are broken, so paintings show without their photos. Geometry and labels are unaffected |
| `small_house.launch.py` from the AWS package fails | That launch file is for Gazebo Classic. Use `hydra_aws_sim aws_small_house.launch.yaml` |

See also [`hydra_ws/src/hydra_aws_sim/README.md`](hydra_ws/src/hydra_aws_sim/README.md) for a
short package-level reference.
