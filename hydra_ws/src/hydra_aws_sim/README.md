# hydra_aws_sim

Run [Hydra](https://github.com/MIT-SPARK/Hydra-ROS) in the
[AWS RoboMaker small house](https://github.com/aws-robotics/aws-robomaker-small-house-world)
in **Gazebo Sim (Harmonic)** on ROS 2 Jazzy, with ground-truth semantics. This is stage 2 of the
pipeline in the [root README](../../../README.md); this page is the simulator reference.

A floating camera rig (RGB-D + gz `segmentation` camera, 640x480 @ 10 Hz, 80° HFOV, 1 m high)
follows an A*-planned tour through every room. Ground-truth odometry is used as TF.

## Run

From the repo root, after building the workspace:

```bash
cd hydra_ws && source install/setup.bash

ros2 launch hydra_aws_sim aws_small_house.launch.py                 # headless Gazebo + Hydra + RViz
ros2 launch hydra_aws_sim aws_small_house.launch.py gui:=true       # also open the Gazebo GUI
ros2 launch hydra_aws_sim aws_small_house.launch.py rviz:=false     # fully headless
```

What happens:

1. Gazebo loads the house, and the camera rig appears at (5.2, −1.0, 1.0) facing north.
2. After 5 s, `tour_driver` plans a collision-free path through 12 waypoints covering every
   room. It spins 360° at each waypoint.
3. Hydra builds the scene graph live. In RViz you can watch the mesh, objects, places, and rooms.
4. When the tour is done, the driver logs `tour finished`. This takes about 6 min.
5. **Press Ctrl-C.** On shutdown, Hydra writes its outputs (see [Outputs](#outputs-and-analysis)). If the process is killed
   with SIGKILL instead, nothing is saved.

This runs the unmodified house and writes to `~/.hydra/aws_small_house`. For a variant, pass
`world:=$PWD/../dataset/scenes/<id>/world.sdf` (an absolute path) and
`map_yaml:=$PWD/../dataset/scenes/<id>/map.yaml`. For batch runs use `scripts/run_tour.sh` /
`scripts/run_variants.sh` (see the [root README](../../../README.md#stage-2-hydra-scene-graphs)).

## Launch arguments

Arguments of `aws_small_house.launch.py` (used directly or through `run_tour.sh`):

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
| `map_yaml` | AWS lidar map | 2D map the tour driver plans on |
| `log_path` | `~/.hydra/aws_small_house` | Hydra output directory |

## Manual driving

With `drive:=false`, send body-frame velocities yourself:

```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r cmd_vel:=/rig/cmd_vel
```

The rig ignores gravity and has no collision shape, so it can pass through walls.
Avoid doing that, or Hydra will map the inside of the walls.

## View a scene in Gazebo only

To just look at a world, open the Gazebo GUI with Hydra, the tour and RViz turned off. The camera
rig is still spawned but stays still. Run from the repo root:

```bash
source /opt/ros/jazzy/setup.bash && source hydra_ws/install/setup.bash
ros2 launch hydra_aws_sim aws_small_house.launch.py gui:=true run_hydra:=false drive:=false rviz:=false

# a scene variant instead (build it first: uv run diag-scene build v003); world:= needs an absolute path
ros2 launch hydra_aws_sim aws_small_house.launch.py world:=$PWD/dataset/scenes/v003/world.sdf \
    gui:=true run_hydra:=false drive:=false rviz:=false
```

Use the launch file rather than plain `gz sim`, because it sets `GZ_SIM_RESOURCE_PATH` so Gazebo can
find the AWS models.

## Outputs and analysis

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
Models commented out in the world (e.g. `Ball_01_002`) are not simulated and are not counted.
The plot is a top-down view showing the trajectory, places colored by room, and objects
(matched vs. unmatched).

For a scene variant (see [`scenes/README.md`](../../../scenes/README.md)), also pass
`--gt <variant>/gt.json` to use that variant's ground truth and hand-labelled rooms. Each Hydra room
is then listed with the ground-truth rooms its places fall in. `--json metrics.json` saves
everything, including which DSG node matched each ground-truth object.

### Reference result (default settings, one full tour)

Two full tours of the unmodified house (the original reference run, and the Step 0 re-run on
2026-11-24 on an RTX 5080):

| Layer | Reference | Re-run |
|---|---|---|
| Buildings | 1 | 1 |
| Rooms | 3 | **2** |
| Places (GVD) | 240 | 242 |
| Surface places | 286 | 279 |
| Objects | 44 | 44 |
| Agent poses | 186 | 183 |

- **Objects:** identical in both runs. All 44 detections match a ground-truth model (100%
  precision) and cover 44 of the 66 object models (67% recall). Most misses are small paintings
  and decorations, ceiling chandeliers the camera never sees, dining chairs that got merged into
  one cluster, and the cooking bench.
- **Rooms vary from run to run.** In the reference run the west side split into 2 rooms along the
  TV wall. In the re-run the whole west wing (the bedroom: 66 of its 69 places) was one room. In
  both runs the open-plan middle and east part of the house (living room, gym, kitchen) became a
  single room. Room segmentation is therefore not deterministic. Compare DSG rooms against the
  hand-labelled rooms in `scenes/rooms.yaml`, not against a fixed room count.

## How it works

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

## Customizing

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

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `package 'gazebo_ros' not found` while building `aws_robomaker_small_house_world` | The AWS patch from the root README is missing |
| `hydra_ros_node: libconfig_utilities.so: cannot open shared object file` | A previous `colcon build` aborted partway. Run a full `colcon build` until it succeeds, then re-source |
| `A link named link has invalid inertia` / `Failed to load a world` | `GZ_SIM_RESOURCE_PATH` is missing `hydra_aws_sim/models`, which holds the fixed ShoeRack model. Use the provided launch file |
| Semantic image is all zeros | The world was generated by an old `make_world.py`. The Label plugin must sit inside each `<include>`. Regenerate the world |
| Hydra logs many `TF_OLD_DATA` / "arrived out of order" warnings | Another sim is publishing on the same topics, usually one left over from an earlier run. Kill stray `gz sim` / `parameter_bridge` processes, or give each run its own `ROS_DOMAIN_ID` **and** `GZ_PARTITION` |
| No output in `~/.hydra/aws_small_house` | Hydra only saves on a clean shutdown. Stop with Ctrl-C or SIGINT (e.g. `timeout -s INT ...`), not SIGKILL |
| `Could not resolve file ../../../../photos/*.jpg` | Harmless. Upstream texture paths are broken, so paintings show without their photos. Geometry and labels are unaffected |
| `small_house.launch.py` from the AWS package fails | That launch file is for Gazebo Classic. Use `hydra_aws_sim aws_small_house.launch.py` |
| `package 'ros_gz_sim' not found` when launching | `sudo apt install ros-jazzy-ros-gz`|
| `package 'aws_robomaker_small_house_world' not found` | `hydra_ws/src/aws_small_house` was never cloned (root README, *Setup*) |
| `gz sdf -k world.sdf` reports `Unable to find uri[model://...]` for every model | `gz sdf` does not read `GZ_SIM_RESOURCE_PATH`. Set `SDF_PATH=hydra_ws/src/hydra_aws_sim/models:hydra_ws/src/aws_small_house/models` |

## Notes

- `worlds/small_house_hydra.sdf` is generated by `scripts/make_world.py` (see [Customizing](#customizing)).
  It adds gz-sim system plugins, a `Label` plugin per model, a 4 ms physics step, and the camera rig.
- `models/aws_robomaker_residential_ShoeRack_01` overrides the upstream model, which has an
  inertia typo (`ixx` given twice, no `izz`) that makes gz sim refuse to load the world.
