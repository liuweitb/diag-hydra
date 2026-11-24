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
# aws_small_house is listed in .gitmodules but not registered as a submodule, so the command
# above does not fetch it. Clone it by hand:
git clone -b ros2 https://github.com/aws-robotics/aws-robomaker-small-house-world.git hydra_ws/src/aws_small_house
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
Models commented out in the world (e.g. `Ball_01_002`) are not simulated and are not counted.
The plot is a top-down view showing the trajectory, places colored by room, and objects
(matched vs. unmatched).

For a scene variant (see [Scene variants](#9-scene-variants-and-the-diag-package)), also pass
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
| `package 'ros_gz_sim' not found` when launching | `sudo apt install ros-jazzy-ros-gz` (§1) |
| `package 'aws_robomaker_small_house_world' not found` | `hydra_ws/src/aws_small_house` was never cloned (§2) |
| `gz sdf -k world.sdf` reports `Unable to find uri[model://...]` for every model | `gz sdf` does not read `GZ_SIM_RESOURCE_PATH`. Set `SDF_PATH=hydra_ws/src/hydra_aws_sim/models:hydra_ws/src/aws_small_house/models` |
| `pytest` fails with `No module named 'lark'` | A sourced ROS env puts ROS's pytest plugins on `PYTHONPATH`. `pyproject.toml` disables them, so run `uv run pytest` from the repo root |

See also [`hydra_ws/src/hydra_aws_sim/README.md`](hydra_ws/src/hydra_aws_sim/README.md) for a
short package-level reference.

## 9. Scene variants and the `diag` package

The error-attribution work (see [`docs/task_prompt.md`](docs/task_prompt.md)) lives in the `diag/`
Python package, managed with `uv`:

```bash
uv sync && uv run pytest -q
```

**Scene variants.** A variant is the small house with furniture moved, removed, added, duplicated, or
swapped. It is described by a short YAML spec in `scenes/specs/`. `uv run diag-scene build --all`
turns each spec into a world SDF, ground truth (objects with class, pose, and room), and a preview
under `dataset/scenes/<id>/`. `hydra_ws/src/hydra_aws_sim/scripts/run_variants.sh` then builds each
variant's DSG with one headless tour. **How to write and edit variants:
[`scenes/README.md`](scenes/README.md).**

| Path | Contents |
|---|---|
| `scenes/rooms.yaml` | Hand-labelled ground-truth room polygons (bedroom, living_room, gym, kitchen), shared by all variants |
| `scenes/specs/*.yaml` | Variant specs (tracked). `v000` = unmodified house |
| `scenes/reference_tour.csv` | Camera path of the reference tour, used to keep placed objects off the rig's path |
| `dataset/scenes/<id>/` | Generated, gitignored: `world.sdf`, `gt.json`, `preview.png`, `hydra/` (DSG), `summary.*` |
| `hydra_aws_sim/scripts/run_tour.sh` | One headless tour of any world, with a clean SIGINT shutdown so Hydra saves its output |
| `hydra_aws_sim/scripts/run_variants.sh` | `run_tour.sh` + `summarize_dsg.py` for a list of variants |

### Navigation tasks and the RAG navigator (offline, on saved DSGs)

```bash
ollama pull qwen2.5:3b && ollama pull llama3.2:3b && ollama pull nomic-embed-text
uv run diag-nav tasks --scenes v000 v001 v002                         # -> dataset/tasks/<scene>.jsonl
uv run diag-nav run --scenes v000 v001 v002 --room-modes hydra oracle \
    --model qwen2.5:3b --k 8 --out dataset/episodes/clean_k8_qwen3b.jsonl
uv run diag-nav report dataset/episodes/clean_k8_qwen3b.jsonl
```

- **Tasks** (`diag/tasks.py`) are built from a variant's ground truth with qualifiers *class*,
  *room*, and *next to <class>* (an object of that class within 1.5 m), e.g. "Find the trash can
  next to the table in the living room." Only qualifier sets that single out the target are kept.
  Each task stores its qualifiers so an ambiguous instruction can be injected by dropping one.
  Attributes are not used because the DSG has only class labels. Each task records the instruction,
  target ID(s), goal, success radius (1 m), and injected errors.
- **Scene graph** (`diag/dsg.py`): building → rooms → places → objects from `dsg.json`, in two room modes:
  - `hydra`: Hydra's own rooms, named from their contents (bed → bedroom, fridge/cabinets →
    kitchen, ...). Merged rooms get one name, so Hydra's natural room-segmentation errors reach the navigator.
  - `oracle`: objects are assigned to the hand-labelled room polygons.
- **Navigator** (`diag/nav.py`): one text chunk per object (class, position, room, 3 nearest objects)
  and per room. `nomic-embed-text` retrieves the top-k objects, and all room chunks are always given.
  The LLM picks one retrieved ID via a JSON schema whose `target` is an enum of those IDs, so it can't
  return an invalid ID. It also gives a reason and a verbalised confidence, and token log-probs give
  a second confidence. Success = the chosen node is within the success radius of the true goal.
  Every step (query, retrieved chunks and scores, prompt, raw LLM output, log-probs, choice,
  distance) is logged per episode.
- **Ground-truth error labels** (`diag/labels.py`, definitions in its docstring) are computed for
  every episode by the same checks, injected or natural. Two refinements of the task taxonomy:
  - Room segmentation counts only when the instruction names a room and the target's (or a
    same-class distractor's) DSG room name is wrong.
  - LLM reasoning counts only when the graph itself rules out the LLM's choice. Otherwise every
    ambiguous instruction would also be labelled an LLM failure.

Preliminary results, clean episodes (DSG built in the same scene, no injection), 194 tasks over
v000–v002, k = 8:

| Navigator | Rooms | Success | Failed | Failure labels (multi-label) |
|---|---|---|---|---|
| qwen2.5:3b | hydra | 60.8% | 76 | room seg. 47, missed det. 32, retrieval 14, LLM 9 |
| qwen2.5:3b | oracle | 82.0% | 35 | missed det. 24, LLM 11, retrieval 7 |
| llama3.2:3b | oracle | 89.7% | 20 | missed det. 18, retrieval 7, LLM 1 |

Every failed episode received at least one label. Median LLM latency was 0.3–0.35 s per episode
on an RTX 5080.
