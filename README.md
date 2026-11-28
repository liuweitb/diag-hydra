# diag-hydra

Running [Hydra](https://github.com/MIT-SPARK/Hydra-ROS) (`hydra_ros`) on ROS 2 Jazzy.

This guide covers running it live in the
[AWS RoboMaker small house](https://github.com/aws-robotics/aws-robomaker-small-house-world),
simulated in **Gazebo Sim (Harmonic)**. A floating RGB-D camera tours the house, and Hydra
builds a 3D scene graph from it. The scene graph has five layers: mesh/objects, places,
rooms, building, and the agent trajectory.

Semantics come from ground truth: every model in the world is tagged with a class, and a
Gazebo segmentation camera renders those tags. No segmentation network is involved.

## Table of contents

1. [Prerequisites](#1-prerequisites)
2. [Get the code](#2-get-the-code)
   - [Patch the AWS world package (required on Jazzy)](#patch-the-aws-world-package-required-on-jazzy)
3. [Build](#3-build)
4. [Run](#4-run)
   - [4.1 One-time setup](#41-one-time-setup)
   - [4.2 Stage 1: scene variants](#42-stage-1-scene-variants)
   - [4.3 Stage 2: Hydra scene graphs](#43-stage-2-hydra-scene-graphs)
   - [4.4 Stage 3: tasks and clean navigation](#44-stage-3-tasks-and-clean-navigation)
   - [4.5 Stage 4: error-injected episode dataset](#45-stage-4-error-injected-episode-dataset)
   - [4.6 Stage 5: error attribution](#46-stage-5-error-attribution)
   - [4.7 Demos (optional)](#47-demos-optional)
   - [Launch arguments](#launch-arguments)
   - [Manual driving](#manual-driving)
   - [View a scene in Gazebo only](#view-a-scene-in-gazebo-only)
5. [Outputs and analysis](#5-outputs-and-analysis)
   - [Reference result (default settings, one full tour)](#reference-result-default-settings-one-full-tour)
6. [How it works](#6-how-it-works)
7. [Customizing](#7-customizing)
8. [Troubleshooting](#8-troubleshooting)
9. [Scene variants and the `diag` package](#9-scene-variants-and-the-diag-package)
   - [Scene suite (13 scenes)](#scene-suite-13-scenes)
   - [Navigation tasks and the RAG navigator (offline, on saved DSGs)](#navigation-tasks-and-the-rag-navigator-offline-on-saved-dsgs)
     - [LLM backend: cloud model (default) or local Ollama](#llm-backend-cloud-model-default-or-local-ollama)
   - [Error injection and the episode dataset (Stage 4)](#error-injection-and-the-episode-dataset-stage-4)
   - [Error attribution (Stage 5)](#error-attribution-stage-5)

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
- For the navigation / attribution stages: an API key for an OpenAI-compatible cloud LLM (see
  [LLM backend](#llm-backend-cloud-model-default-or-local-ollama)). Ollama is optional; you only need it to
  run the original local models.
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

The pipeline has five stages. Stages 1 and 3–5 are plain Python (`uv run ...`, from the repo root).
Stage 2 runs Gazebo + Hydra and needs the ROS workspace sourced. Every stage reads the previous
stage's output from `dataset/`, so you can stop after any stage and continue later. The commands
below share the shell variables `$S` (scene list, set in stage 3) and `$D` (dataset, set in stage 4).

| Stage | What it does | Command | Output | Time / cost |
|---|---|---|---|---|
| 1 | Build the scene variants | `diag-scene build` | `dataset/scenes/<id>/` (world, ground truth, tour map) | fast |
| 2 | Build a Hydra scene graph per variant | `run_variants.sh` | `dataset/scenes/<id>/hydra/backend/dsg.json` | ~6 min per scene |
| 3 | Generate tasks, run the navigator on clean graphs | `diag-nav tasks`, `diag-nav run` | `dataset/tasks/`, `dataset/episodes/` | one LLM call per episode |
| 4 | Inject errors, build the labelled episode dataset | `diag-nav dataset` | `dataset/episodes/<name>.jsonl` | ~25 min |
| 5 | Attribute failures to error types, write the report | `diag-attrib` | `docs/results/` | thousands of LLM calls (cached) |

The reasoning behind each stage is in [`docs/pipeline.md`](docs/pipeline.md); details and results
are in [§9](#9-scene-variants-and-the-diag-package).

### 4.1 One-time setup

```bash
# ROS side (stage 2): build the workspace once (§3)
# Python side (stages 1, 3-5)
uv sync && uv run pytest -q
cp .env.example .env          # put your key in DIAG_LLM_API_KEY (or export OPENAI_API_KEY); needed from stage 3 on
```

See [LLM backend](#llm-backend-cloud-model-default-or-local-ollama) to use another provider or local Ollama.

### 4.2 Stage 1: scene variants

**How it works.** `v000` is the unmodified AWS house. Every other variant rearranges it the way people
rearrange a home. The house is split into five fixed regions (`scenes/rooms.yaml`), and a variant spec
(`scenes/specs/<id>.yaml`) gives each region a room function (bedroom, kitchen, ...) and picks one
hand-curated furniture layout per function from `scenes/layouts.yaml`. So rooms can move between
regions, and furniture can move within a room. Furniture groups (bed + nightstands, a dining set)
move together and carry what rests on them. The build places every model, then checks the result:
no collisions, wall-backed furniture against a wall, every object in a room it belongs in, every
region reachable, and a camera tour that can still be planned. It also rasterizes the furniture into a
2D map so the tour in stage 2 plans around it. The ground truth (`gt.json`) records each object's
class, pose and room *in this variant*; tasks and error labels in later stages are computed from it.

```bash
uv run diag-scene build --all           # every spec in scenes/specs/ (v000-v012); or: diag-scene build v003
```

Each variant gets `world.sdf`, `gt.json`, `preview.png` and a tour map in `dataset/scenes/<id>/`. The build
reports any placement problem (collisions, unreachable regions, ...). Add `--strict` to fail on them.
To edit or add variants, see [`scenes/README.md`](scenes/README.md).

### 4.3 Stage 2: Hydra scene graphs

**How it works.** `run_tour.sh` launches Gazebo with the variant's world and a floating RGB-D camera
rig. The tour driver plans an A* path on the variant's map through 12 waypoints and spins 360° at
each one. Semantics come from a Gazebo segmentation camera that renders each model's ground-truth
class, so there is no segmentation network. Hydra turns depth, labels and ground-truth odometry into a
3D scene graph: mesh/objects → places → rooms → building. Each object node has a class, position,
bounding box and last-seen time. When the driver logs `tour finished`, the script sends SIGINT so
Hydra saves the graph (it saves nothing if killed). `summarize_dsg.py` then matches the graph's objects
to the ground truth by class within 1 m, and `verify-dsg` checks that every object this variant moved or
added has a same-class node at its new spot, and that removed objects have none at their old spot. Each run uses its own `ROS_DOMAIN_ID` and `GZ_PARTITION`, so a stray
sim can't interfere. [§6](#6-how-it-works) describes the ROS/Gazebo plumbing.


In a shell with the ROS workspace sourced, run one headless tour per variant (about 6 min each):

```bash
source /opt/ros/jazzy/setup.bash && source hydra_ws/install/setup.bash
hydra_ws/src/hydra_aws_sim/scripts/run_variants.sh dataset/scenes/v0{00,01,02,03,04,05,06,07,08,09,10,11,12}
uv run diag-scene verify-dsg --all      # check each variant's changes made it into its DSG
```

`run_variants.sh` skips variants that already have a DSG (`--force` rebuilds them). For each variant
it writes the DSG to `<id>/hydra/` and a summary to `<id>/summary.{txt,json}` and `<id>/dsg.png`
(see [§5](#5-outputs-and-analysis)). To run a single world, use
`run_tour.sh <world.sdf> <log_path> [max_minutes]` from the same directory.

#### Watching a tour live

To see Hydra build the scene graph in RViz, launch the sim directly instead:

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
5. **Press Ctrl-C.** On shutdown, Hydra writes its outputs (see §5). If the process is killed
   with SIGKILL instead, nothing is saved.

This runs the unmodified house and writes to `~/.hydra/aws_small_house`. For a variant, pass
`world:=$PWD/../dataset/scenes/<id>/world.sdf` (an absolute path) and
`map_yaml:=$PWD/../dataset/scenes/<id>/map.yaml`.

### 4.4 Stage 3: tasks and clean navigation

**How it works.**
- **Tasks** (`diag/tasks.py`) are generated from each variant's ground truth, using up to three
  qualifiers: class, room, and "next to <class>" (within 1.5 m), e.g. "Find the trash can next to the
  table in the living room." A task is kept only if its qualifiers single out exactly one object, even
  when "next to" is widened by 0.5 m. The success radius is 1 m.
- **The scene graph** (`diag/dsg.py`) is loaded from `dsg.json` in one of two room modes. `hydra` uses
  Hydra's own rooms, named from their contents (bed → bedroom), so Hydra's real room-segmentation
  mistakes reach the navigator. `oracle` puts each object in the hand-labelled room it lies in.
- **The RAG navigator** (`diag/nav.py`) writes one text chunk per object (class, position, room,
  3 nearest objects) and one per room. It embeds the instruction and retrieves the top-k object chunks
  (k = 8); room chunks are always included. The LLM then picks one retrieved node through a JSON
  schema whose `target` is an enum of the retrieved IDs, so it can't return an invalid ID. It also
  gives a reason and a confidence. The episode succeeds if the chosen node is within 1 m of the goal.
- Every step (query, retrieved chunks and scores, prompt, raw output, log-probs, choice, distance)
  is logged in the episode record. Stage 5 works from this log.


```bash
S="v000 v001 v002 v003 v004 v005 v006 v007 v008 v009 v010 v011 v012"
uv run diag-nav tasks --scenes $S                                   # -> dataset/tasks/<scene>.jsonl
uv run diag-nav run --scenes $S --room-modes hydra oracle --k 8 \
    --out dataset/episodes/clean_k8_cloud.jsonl                     # --model defaults to $DIAG_LLM_MODEL
uv run diag-nav report dataset/episodes/clean_k8_cloud.jsonl
```

`diag-nav tasks` must run first: both `run` and the stage 4 `dataset` command read the task files.
The `run` step is a baseline (no injected errors) and is not needed by later stages.

### 4.5 Stage 4: error-injected episode dataset

**How it works.** Real failures are too few, and almost all of them are room merges, so each of the
seven error types has an injector (`diag/inject.py`):

| Error type | Injection |
|---|---|
| Stale scene graph | navigate with the graph from another variant, where the target or a reference object moved |
| Missed detection | remove the target node, or all reference nodes |
| Misclassification | relabel the target or a reference node |
| Room segmentation | move the target to another room, merge rooms, or move a same-class node into the named room |
| Ambiguous instruction | drop the room or "next to" qualifier so more than one object matches |
| Retrieval failure | lower k, add distractor chunks, or add noise to the embeddings |
| LLM reasoning | a misleading hint plus sampled decoding (T = 1.5) |

The dataset has one category per plan: clean, each single error, 13 pairs and 5 triples, with
`--per-category` episodes each. After the navigator runs, **ground-truth labels** (`diag/labels.py`)
are computed by checks that compare the graph, retrieval and choice with the ground truth. The same
checks run on every episode, so they also catch natural errors (e.g. Hydra's room merges), and a plan
whose injection didn't take effect is rejected and redrawn. A later stage is only blamed when its
input was good enough: a misclassified target that isn't retrieved counts as misclassification, not
also as a retrieval failure.


```bash
D=dataset/episodes/dataset_cloud.jsonl
uv run diag-nav dataset --scenes $S --per-category 40 --out $D
uv run diag-nav dataset-report $D
```

Use a new file name for each navigator model; don't mix episodes from different navigators
(see [LLM backend](#llm-backend-cloud-model-default-or-local-ollama)).

### 4.6 Stage 5: error attribution

**How it works.** For each *failed* episode, an attributor outputs one probability per error type
(several can be true at once). Methods (a)–(c) only see what the robot has at test time: the
instruction, the graph it used, the retrieval results, and the LLM's output and confidences. They
never see ground truth, labels, or the injection plan.

- **Evidence features** (`diag/attrib/features.py`): 29 features that re-check the pipeline's own
  intermediate results against the instruction. For example: no node of the class (→ missed detection),
  the class exists but nothing fits (→ misclassification), matches only when the room is ignored
  (→ room segmentation), two or more matches (→ ambiguity), a match exists but wasn't retrieved
  (→ retrieval), a fitting node was retrieved but not chosen (→ LLM). A stale graph looks consistent
  but still fails.
- **(a) Rules:** one hand-written rule per type over the features; its precision on the training
  folds becomes its probability.
- **(b) Logistic regression:** one per type on the 29 features, Platt-calibrated.
- **(c) LLM attributor:** a small LLM reads the failure trace (optionally with few-shot examples and
  the features as text) and answers per type, either with a number or as true/false with token
  log-probs. The output is Platt-calibrated per type.
- **(d) Oracle replay:** replaces one stage at a time with its ground-truth oracle and re-runs the
  navigator; the type is to blame if that fix turns the failure into a success. `--shapley N` also
  computes exact Shapley values over all 128 combinations of fixes for N episodes. It needs ground
  truth, so it is an upper bound, not a deployable method.

Evaluation uses scene-grouped 4-fold cross-validation: everything fitted (rule precisions,
regressions, calibration, few-shot examples) comes from scenes other than the test scene.
Full details: [`docs/pipeline.md` §5](docs/pipeline.md#5-error-attribution).


```bash
uv run diag-attrib llm    --dataset $D --prompt few_evidence --readout logprob   # (c) LLM attributor
uv run diag-attrib oracle --dataset $D --shapley 40                             # (d) oracle replay
uv run diag-attrib report --dataset $D --out docs/results                       # all methods, tables + figures
```

The rule and logistic baselines, (a) and (b), are fitted inside `report`. Results from `llm` and
`oracle` are cached, so `report` can be re-run without new LLM calls. The output is
`docs/results/results.md`.

### 4.7 Demos (optional)

**How it works.** `demo` walks one failed episode through the whole pipeline in the terminal. It
shows the instruction, the retrieved chunks and the navigator's choice, re-runs the navigator live,
then runs all four attributors (fitting (a) and (b) on the other scene folds). Only at the end does it
reveal what was injected and the ground-truth labels, and it saves a map of the episode to
`docs/results/demo_<episode>.png`. `sim-demo` replays the same episode in Gazebo with a TIAGo robot in that episode's
scene. In phase 1 the robot drives to the navigator's wrong choice. In phase 2 the error the logistic
attributor ranks first is fixed with its oracle, the navigator is re-run, and the robot drives to the
new choice. The run is saved as `docs/results/sim_demo_<episode>.gif`.


```bash
uv run diag-attrib demo --dataset $D --episode ep00320              # one failed episode, live in the terminal (~20 s)

hydra_ws/src/hydra_aws_sim/scripts/setup_tiago.sh                   # once: fetch the TIAGo robot model
uv run diag-attrib sim-demo --dataset $D --episode ep00320          # replay it in Gazebo with TIAGo (~3 min)
```

Episode IDs differ between datasets; `--random N` picks a random failed episode. See
[Error attribution](#error-attribution-stage-5) for the Gazebo demo's options.

### Launch arguments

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

### Manual driving

With `drive:=false`, send body-frame velocities yourself:

```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -r cmd_vel:=/rig/cmd_vel
```

The rig ignores gravity and has no collision shape, so it can pass through walls.
Avoid doing that, or Hydra will map the inside of the walls.

### View a scene in Gazebo only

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
| `small_house.launch.py` from the AWS package fails | That launch file is for Gazebo Classic. Use `hydra_aws_sim aws_small_house.launch.py` |
| `package 'ros_gz_sim' not found` when launching | `sudo apt install ros-jazzy-ros-gz` (§1) |
| `package 'aws_robomaker_small_house_world' not found` | `hydra_ws/src/aws_small_house` was never cloned (§2) |
| `gz sdf -k world.sdf` reports `Unable to find uri[model://...]` for every model | `gz sdf` does not read `GZ_SIM_RESOURCE_PATH`. Set `SDF_PATH=hydra_ws/src/hydra_aws_sim/models:hydra_ws/src/aws_small_house/models` |
| `pytest` fails with `No module named 'lark'` | A sourced ROS env puts ROS's pytest plugins on `PYTHONPATH`. `pyproject.toml` disables them, so run `uv run pytest` from the repo root |

See also [`hydra_ws/src/hydra_aws_sim/README.md`](hydra_ws/src/hydra_aws_sim/README.md) for a
short package-level reference.

## 9. Scene variants and the `diag` package

**How the whole pipeline and the error attribution work: [`docs/pipeline.md`](docs/pipeline.md).**

The error-attribution work (see [`docs/task_prompt.md`](docs/task_prompt.md)) lives in the `diag/`
Python package, managed with `uv`:

```bash
uv sync && uv run pytest -q
```

**Scene variants.** A variant is the small house rearranged the way people actually rearrange a
home. Furniture changes place within a room, and **rooms change place in the house**: the dining room
can move to where the bedroom was, the bedroom to the north alcove, the living room into the west wing.
The house is split into five fixed regions (`scenes/rooms.yaml`): `west_north` and `west_south` (the
west wing on either side of its partition wall), `centre`, `alcove` and `east`. Each variant gives every
region a room function (bedroom, living room, kitchen, gym, dining room, office). Each function has a
small library of hand-curated **layouts** in `scenes/layouts.yaml`, and each layout says which
region(s) it furnishes. A variant spec in `scenes/specs/` picks one layout per function and can add its
own hand edits. `uv run diag-scene build --all` turns each spec into a world SDF, ground truth (objects
with class, pose and room *in this variant*), a top-down preview with real furniture footprints, and a
tour map. Every placement is checked:

- no collisions with walls or other furniture
- wall-backed furniture stands against a wall
- every piece of furniture is in a room it belongs in (no bed left behind in what is now the dining room)
- every region is reachable
- the camera tour can still be planned

`hydra_ws/src/hydra_aws_sim/scripts/run_variants.sh` then builds each variant's DSG with one headless
tour. **How to review, edit and add layouts and variants: [`scenes/README.md`](scenes/README.md).**

Room ground truth is per variant. An object's `room` in `gt.json` is the *function* of the room it is
in, and task text, the oracle scene graph's rooms and the error labels all follow it. If a graph built
in one variant is used in another where the rooms moved, its room labels are stale too.

| Path | Contents |
|---|---|
| `scenes/rooms.yaml` | The 5 hand-labelled regions, their function in the unmodified house, and the room function names |
| `scenes/layouts.yaml` | Curated layouts per room function (with the regions they use) and furniture groups (bed + nightstands, dining set, ...) |
| `scenes/specs/*.yaml` | Variant specs (tracked): one layout per room function + optional extra ops. `v000` = unmodified house |
| `dataset/scenes/<id>/` | Generated, gitignored: `world.sdf`, `gt.json` (incl. `room_plan`: region -> function), `preview.png`, `map.{pgm,yaml}` + `tour.csv` (the tour planned around this variant's furniture), `hydra/` (DSG), `summary.*` |
| `hydra_aws_sim/scripts/run_tour.sh` | One headless tour of any world, with a clean SIGINT shutdown so Hydra saves its output. Plans on the `map.yaml` next to the world if there is one |
| `hydra_aws_sim/scripts/run_variants.sh` | `run_tour.sh` + `summarize_dsg.py` for a list of variants |

### Scene suite (13 scenes)

`v000` is the unmodified house. `v001`–`v012` are curated room plans (rebuilt 2026-11-26). Seven of
them move at least one room to another region; the others rearrange the furniture inside the rooms.

| Scene | Rooms moved | Layouts | Changed (new) | Removed |
|---|---|---|---|---|
| v000 | — | — | 0 | 0 |
| v001 | dining room → west_north (old bedroom), bedroom → alcove, gym → west_south | + sofa faces TV | 26 | 0 |
| v002 | living room → west_north, dining room → centre, bedroom → west_south only | + gym mirrored, fridge in the corner | 29 (1) | 0 |
| v003 | — | twin beds, office corner in the gym, fridge in the corner, bedroom TV removed | 14 (5) | 2 |
| v004 | — | bed faces north, sofa turned, gym mirrored, dining set in the living room | 24 (1) | 0 |
| v005 | gym → west_south, dining room → alcove, bedroom → west_north only | + armchair, fridge in the corner | 15 (2) | 0 |
| v006 | — | bed in the south half, sofa turned, fridge in the corner, gym ball removed | 15 (1) | 1 |
| v007 | all: living room → west_north, gym → west_south, bedroom → alcove, dining room → centre | + fridge in the corner | 28 (1) | 0 |
| v008 | dining room → west_north, bedroom → west_south | + armchair, office corner in the gym | 22 (4) | 0 |
| v009 | — | bed on the west wall, sofa turned, gym mirrored, fridge in the corner | 21 (1) | 0 |
| v010 | office → west_south, bedroom → west_north only | + sofa faces TV, gym mirrored, dining set in the living room | 23 (3) | 0 |
| v011 | — | twin beds, armchair, dining set in the living room | 14 (3) | 1 |
| v012 | dining room → west_north, bedroom → west_south | + gym mirrored, armchair, fridge in the corner, trash can moved | 25 (2) | 0 |

"Changed" counts objects that moved (including things carried along, such as the tableware on a moved
table), were added, or were duplicated. All 13 build with 0 problems. The remaining notes are a
few objects more than 3 m from the camera tour, and tour waypoints that now have furniture on them.

**The DSGs of v001–v012 have to be rebuilt** (about 6 min each, about 75 min in total):

```bash
source /opt/ros/jazzy/setup.bash && source hydra_ws/install/setup.bash
hydra_ws/src/hydra_aws_sim/scripts/run_variants.sh dataset/scenes/v0{01,02,03,04,05,06,07,08,09,10,11,12}
uv run diag-scene verify-dsg --all
```

`diag-scene build` moved the DSGs of the earlier random variants to `dataset/scenes/<id>/stale/<time>/`.
The task, episode and attribution results further down were computed on those earlier variants, and
have to be regenerated after the rebuild.

<details><summary>Earlier random suite (2026-11-24, retired): 6–8 random edits per scene</summary>

| Scene | Edits | Hydra rooms | DSG objects | Object recall | Precision | Changes captured |
|---|---|---|---|---|---|---|
| v000 | — | 2 | 44 | 67% | 100% | — |
| v001 | 6 | 2 | 46 | 69% | 100% | 6/6 |
| v002 | 6 | 1 | 47 | 70% | 100% | 6/6 |
| v003 | 7 | 2 | 46 | 69% | 100% | 6/7 |
| v004 | 7 | 2 | 44 | 67% | 100% | 6/6 |
| v005 | 7 | 2 | 45 | 68% | 100% | 7/7 |
| v006 | 6 | 2 | 47 | 69% | 100% | 5/5 |
| v007 | 8 | 1 | 46 | 70% | 100% | 7/7 |
| v008 | 8 | 3 | 46 | 67% | 98% | 7/8 |
| v009 | 7 | 2 | 45 | 68% | 100% | 6/6 |
| v010 | 8 | 1 | 47 | 69% | 100% | 7/8 |
| v011 | 8 | 1 | 45 | 68% | 100% | 6/6 |
| v012 | 8 | 2 | 49 | 72% | 100% | 8/8 |

Hydra produced 1–3 rooms; living room, gym and kitchen were merged in every scene. These variants
moved single chairs, trash cans and balls to random free spots, which left every room's layout
looking like the default house.
</details>

### Navigation tasks and the RAG navigator (offline, on saved DSGs)

#### LLM backend: cloud model (default) or local Ollama

The navigator, the LLM attributor and the oracle replay all call one small client, `diag/llm.py`.
No local GPU or Ollama is needed. By default the client calls a lightweight model on an
**OpenAI-compatible cloud API**, using structured JSON output and token log-probs for the chat model.
The defaults are OpenAI `gpt-5.4-nano` for chat and `text-embedding-3-small` for embeddings.
Configure it with environment variables or with a git-ignored `.env` file in the repo root:

```bash
cp .env.example .env          # then put your key in DIAG_LLM_API_KEY (or export OPENAI_API_KEY)
```

| Variable | Default | Meaning |
|---|---|---|
| `DIAG_LLM_BACKEND` | `openai` | `openai` = any OpenAI-compatible API; `ollama` = the old local setup |
| `DIAG_LLM_BASE_URL` | `https://api.openai.com/v1` | Base URL, e.g. Together, Fireworks, OpenRouter (or a self-hosted vLLM / llama.cpp server, `http://<host>:<port>/v1`) |
| `DIAG_LLM_API_KEY` | `$OPENAI_API_KEY`, for `api.openai.com` only | Bearer token. `OPENAI_API_KEY` is never sent to other hosts |
| `DIAG_LLM_MODEL` | `gpt-5.4-nano` | Default `--model` for `diag-nav` / `diag-attrib llm` |
| `DIAG_EMBED_MODEL` | `text-embedding-3-small` | Retrieval embeddings |
| `DIAG_EMBED_BACKEND`, `DIAG_EMBED_BASE_URL`, `DIAG_EMBED_API_KEY` | same as chat | Embeddings from another provider, e.g. when the chat provider has no `/embeddings` |
| `DIAG_MODEL_ALIASES` | (none) | `name=provider_name,...`, e.g. `llama3.2:3b=meta-llama/Llama-3.2-3B-Instruct-Turbo` |

Notes:
- **Provider requirements.** The chat model must support `response_format: json_schema` with strict
  schemas. The navigator restricts `target` to an enum of the retrieved IDs, so the schema must be
  enforced. The `logprob` readouts also need `logprobs` + `top_logprobs` (up to 10). OpenAI and
  Fireworks support this, for example. If a provider returns no log-probs, the token-probability
  fields are left empty and the logprob attributor outputs 0.5 for every type. Use
  `--readout verbal` with such providers.
- **Cost and rate limits.** One episode is one chat call. `diag-nav dataset` and the attributor grid
  make a few thousand calls. HTTP 429/5xx responses are retried with backoff. Embeddings are cached
  in `dataset/cache/embeddings.sqlite`, keyed by model name.
- **Reproducing the existing results.** Every number below was produced with local
  `llama3.2:3b` + `nomic-embed-text`. Each episode record stores the models it used, and oracle
  replay and the demos re-run with those models. To replay `dataset_v2`, either use
  `DIAG_LLM_BACKEND=ollama` or map the names with `DIAG_MODEL_ALIASES` to a cloud provider that
  hosts the same models. A new cloud navigator changes retrieval and choices, so build a new dataset
  with it (`diag-nav dataset ... --out dataset/episodes/dataset_cloud.jsonl`) rather than mixing it
  with `dataset_v2`.
- **Local fallback** (the original setup): `export DIAG_LLM_BACKEND=ollama` (honours `OLLAMA_HOST`),
  then
  ```bash
  ollama pull llama3.2:3b && ollama pull nomic-embed-text          # navigator + embeddings
  ollama pull qwen2.5:3b && ollama pull llama3.2:1b && ollama pull qwen2.5:7b   # comparisons / ablations
  ```
- **Which OpenAI models work** (checked 2026-11-26 with one structured-output call each: strict JSON
  schema, `temperature=0`, log-probs):

  | Model | Works | Note |
  |---|---|---|
  | `gpt-5.4-nano` (default), `gpt-5.4-mini` | yes | at most 5 `top_logprobs`; the client lowers the request automatically |
  | `gpt-4.1-mini`, `gpt-4o-mini` | yes | |
  | `gpt-5-nano` | no | no log-probs ("not allowed to request logprobs") |
  | `gpt-4.1-nano` | no | retired (HTTP 404) |

  `uv run python -c "from diag import llm; print(sorted(llm.served_models()))"` lists what your key can use.
- **Replaying recorded episodes on the cloud.** Oracle replay and the demos re-run the navigator and
  embedding model *recorded in each episode*. For `dataset_v2` these are `llama3.2:3b` and
  `nomic-embed-text`, which OpenAI does not serve. The commands check this first (`llm.serves`):
  - `diag-attrib oracle` stops with an explanation. Pass `--nav-model gpt-5.4-nano --embed-model
    text-embedding-3-small` to replay with the cloud models. That is a different navigator, so its
    results go to separate files (`oracle_single_<nav>_<embed>.jsonl`), and the "replay reproduces the
    failure" rate shows how far it is from the log.
  - `diag-attrib demo` / `sim-demo` fall back to the configured cloud models and print a NOTE; the
    logged choice is still shown, but the live re-runs (and phase 2 of the Gazebo demo) use the cloud
    navigator.
  - For results that are fully consistent on the cloud, build a dataset with the cloud navigator
    (`diag-nav dataset ... --out dataset/episodes/dataset_cloud.jsonl`). Its episodes record
    `gpt-5.4-nano`, so replay and the demos re-run exactly that.

```bash
uv run diag-nav tasks --scenes v000 v001 v002                         # -> dataset/tasks/<scene>.jsonl
uv run diag-nav run --scenes v000 v001 v002 --room-modes hydra oracle \
    --k 8 --out dataset/episodes/clean_k8_cloud.jsonl                # default --model $DIAG_LLM_MODEL
uv run diag-nav report dataset/episodes/clean_k8_cloud.jsonl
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
  and per room. The embedding model (`DIAG_EMBED_MODEL`; `nomic-embed-text` for the results below) retrieves the top-k objects, and all room chunks are always given.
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

Generated tasks must also stay unambiguous if "next to" is widened by 0.5 m. Without this margin,
the small offset between DSG node positions and model origins turned borderline relations into
DSG-level ambiguity that no check explained.

Preliminary results, clean episodes (DSG built in the same scene, no injection), 172 tasks over
v000–v002, k = 8:

| Navigator | Rooms | Success | Failed | Failure labels (multi-label) |
|---|---|---|---|---|
| qwen2.5:3b | hydra | 68.6% | 54 | room seg. 36, missed det. 23, LLM 1 |
| qwen2.5:3b | oracle | 84.9% | 26 | missed det. 18, LLM 8 |
| llama3.2:3b | hydra | 70.9% | 50 | room seg. 32, missed det. 27, LLM 1 |
| llama3.2:3b | oracle | 91.3% | 15 | missed det. 15 |

Every failed episode received at least one label. Median LLM latency was 0.30–0.34 s per episode
on an RTX 5080. Under the earlier, looser retrieval label, these runs showed 7–13 retrieval failures.
All of them were knock-on effects of a missing reference object (see Stage 4 notes). Re-runs
reproduce Llama exactly. Qwen moved by 1.7 points with Hydra rooms (66.9% → 68.6%) after a
tie-breaking fix in the nearby-object list.

**Navigator model: `llama3.2:3b`.** Both ~3B candidates were run on the same 172 tasks in both room
modes. Llama-3.2-3B was better on every measure:
- success 4–6 points higher (70.9% vs 66.9% with Hydra rooms, 91.3% vs 84.9% with oracle rooms)
- fewer LLM reasoning failures (0–1 vs 2–7)
- a verbalised confidence that actually varies (0.40–0.95 vs 0.80–1.00), which makes it a more
  useful signal for attribution
- slightly faster (0.30 vs 0.34 s median)

Neither model produced invalid JSON. Qwen2.5-3B's typical mistake was picking the *reference*
object ("the appliance near the desk" → the chair next to the desk). The model used for *attribution*
is chosen separately, by experiment (Stage 5).

### Error injection and the episode dataset (Stage 4)

```bash
uv run diag-nav dataset --scenes v000 v001 v002 --per-category 30 --out dataset/episodes/dataset_v1.jsonl
uv run diag-nav dataset-report dataset/episodes/dataset_v1.jsonl
```

Each error type has its own injector (`diag/inject.py`). Injectors can be combined, and each
injection is **verified by the same check that produces the ground-truth label**. A plan whose
injection doesn't take is rejected and a new task is drawn.

| Error type | Injection | Verified by |
|---|---|---|
| Stale scene graph | Graph built in variant A, robot in variant B, where the target or a reference object moved > 1 m, appeared, or disappeared | Pose diff of target/references between the two variants' ground truth |
| Missed detection | Remove the target node, or all reference nodes | No node matches the true object |
| Misclassification | Relabel the target or a reference node to another class present in the graph | Node class ≠ true class |
| Room segmentation | Oracle rooms only: move the target to another room, merge its room with another (renamed from contents), or move a same-class node into the instruction's room | Target's room name ≠ true room, or a false member under the instruction's room |
| Ambiguous instruction | Drop the room or "next to" qualifier so that > 1 object matches | Number of true matching instances > 1 |
| Retrieval failure | Lower k below the target's rank, add 6–12 distractor index entries (shown but not selectable), or add Gaussian noise to the document embeddings | Target's rank recomputed ≥ k |
| LLM reasoning | Misleading prompt hint + sampled decoding (T = 1.5) on the same navigator | Post hoc: only episodes where the LLM check fires are kept |

Notes:
- **LLM reasoning failures are hard to induce in Llama-3.2-3B.** I measured candidate methods on
  30 clean tasks:
  - greedy decoding: 0/30
  - misleading hint alone: ≤ 2/30
  - Llama-3.2-1B: 4/30
  - T = 1.5 alone: 4/30
  - hint + T = 1.5: 6/30

  So LLM-planned episodes are rejection-sampled (about 1 in 15 runs is kept). Every other episode
  uses greedy decoding.
- **Downstream stages are only blamed when their input was sufficient** (`diag/labels.py`).
  Retrieval failure and LLM reasoning require the graph to describe the target in a way that
  satisfies the instruction. A misclassified target that isn't retrieved is labelled
  misclassification, not also retrieval failure. As a result, some combinations are impossible
  by definition, e.g. retrieval failure + misclassified target.
- Graph perturbations keep node IDs stable, so ground truth matched on the clean graph stays valid.
- **Dataset categories**: clean, each of the 7 single errors, 13 two-error and 5 three-error
  combinations, 30 episodes each. Room mode is 50/50 Hydra/oracle, except oracle whenever a room
  error is injected. Natural errors (Hydra room merges, undetected objects, natural retrieval
  misses) are labelled too, so an episode's ground-truth label set can be larger than its planned set.
- Each episode record holds everything (prompt, retrieval, LLM output, log-probs, injection
  ops, labels, evidence). Attribution methods must only use the test-time fields (Stage 5).

**Dataset v2, the main dataset** (`dataset/episodes/dataset_v2.jsonl`):
- 13 scenes (v000–v012), 753 tasks, Llama-3.2-3B, k = 8, seed 0
- 40 episodes per planned category
- about 25 min to build

| | Episodes |
|---|---|
| Total | 1037 (26 categories × 40; one 3-error category reached 37 before the plan limit) |
| Planned clean / single / 2-error / 3-error | 40 / 280 / 520 / 197 |
| Failed | 866 |
| Failed, by ground-truth label-set size 1 / 2 / 3 / 4 | 166 / 425 / 274 / 1 |
| Successful | 171 (20 with no error present, 151 with a benign error present) |
| Failed episodes per label (natural, i.e. not planned, in brackets) | stale 289 (0), missed det. 299 (74), misclass. 181 (0), room seg. 393 (63), ambiguous 402 (0), retrieval 197 (0), LLM 81 (1) |

Every planned injection was confirmed by its check (100% for all 7 types), and every failed episode
has at least one label.

`dataset_v1.jsonl` (scenes v000–v002 only, 30 per category, 778 episodes) is the preliminary
version used while developing the methods.

Known limitations:
- **LLM-reasoning examples are scarce (81) and induced artificially** (hint + T = 1.5).
- **Successful episodes are few** (171), so the dataset is about attribution *given* failure, not
  failure detection.
- **Rare unexplained failures.** Over the 1,506 clean 13-scene episodes, 2 failed with no label
  (0.13%; 0 of 866 in dataset v2). The scene graph's object centroids sit up to ~0.5 m from the
  model origins used as ground truth, so a "next to" relation that holds in ground truth (≤ 1.5 m)
  can fail in the graph. The generator guards against the opposite case (a second object coming
  within 1.5 + 0.5 m), but not this one.

Clean navigation over all 13 scenes (`clean_k8_llama323b_13scenes.jsonl`, 753 tasks per room mode):
70.3% success with Hydra rooms, 89.2% with oracle rooms.

### Error attribution (Stage 5)

Literature review and method choice: [`docs/literature_review.md`](docs/literature_review.md).

```bash
D=dataset/episodes/dataset_v2.jsonl
uv run diag-attrib llm --dataset $D --prompt few_evidence --readout logprob   # (c), cached; --model defaults to $DIAG_LLM_MODEL
# the cached (c) results were made with --model llama3.2:3b on the Ollama backend
uv run diag-attrib oracle --dataset $D --shapley 40                                                # (d), cached
uv run diag-attrib report --dataset $D --out docs/results       # all tables + figures -> docs/results/results.md
uv run diag-attrib demo --dataset $D --episode ep00320          # one failed episode end to end, live (~20 s); --random N for others
```

**Gazebo demo.** `diag-attrib sim-demo` replays one failed episode with a PAL **TIAGo** mobile manipulator
in the episode's scene (`run_demo.sh` sources `/opt/ros/jazzy` and `hydra_ws/install` itself if needed;
Hydra is not run; ~3 min). One-time setup of the robot model (clones PAL's Apache-2.0 description
packages, pinned commits, into the git-ignored `hydra_ws/third_party/`; nothing is built or installed):

```bash
hydra_ws/src/hydra_aws_sim/scripts/setup_tiago.sh                    # -> hydra_ws/third_party/tiago_model/
cd hydra_ws && colcon build --packages-select hydra_aws_sim && cd ..  # launch file gained a map_yaml argument
uv run diag-attrib sim-demo --dataset $D --episode ep00320           # Gazebo GUI; --no-gui for headless
uv run diag-attrib sim-demo --dataset $D --episode ep00320 --compose-only   # re-render the GIF only
uv run diag-attrib sim-demo --dataset $D --episode ep00320 --robot rig      # the old floating camera rig
```

Phase 2 re-runs the episode's navigator (`llama3.2:3b` + `nomic-embed-text` for `dataset_v2`). On the
cloud backend, which does not serve them, the demo uses the configured cloud models and says so (see
*Replaying recorded episodes on the cloud* above), so phase 2's choice can differ from what the local
navigator would pick. Run it with `DIAG_LLM_BACKEND=ollama` to replay the local navigator exactly.

- **Robot.** `setup_tiago.sh` runs xacro on `tiago.urdf.xacro` (PMB2 base, TIAGo arm, PAL gripper, Orbbec
  Astra head camera, no laser) and `make_tiago_model.py` converts it to SDF. `gz_ros2_control` is not
  installed here, so ros2_control is replaced by Gazebo systems: DiffDrive on the wheel joints
  (`/rig/cmd_vel`), OdometryPublisher (`/rig/odom`) and JointPositionController holding torso, arm,
  gripper and head in PAL's tucked "home" pose. The head RGB-D camera publishes on the rig's topics.
- **Planning map.** The TurtleBot lidar map only has table legs, so a full-size robot would drive into
  table tops. `make_scene_map.py` adds the footprint of every collision triangle between 0.05 and 1.4 m
  at the object poses of *this* scene variant (COLLADA collision meshes of the AWS models) and the
  tour driver's A* plans on that.
- **Phases.** 1: TIAGo drives to the navigator's choice (orange marker; green = true target): the
  failure. 2: the error the logistic attributor ranks first is fixed with its oracle, the navigator is
  re-run live and TIAGo drives to the new choice. An overhead camera and the head camera are recorded
  into `docs/results/sim_demo_<episode>.gif`, with the diagnosis. The demo world (scene without ceiling,
  TIAGo, markers, overhead camera) and the scene map are written to `dataset/demo/<episode>/`.

| Method | Code | Inputs |
|---|---|---|
| (a) Rules | `diag/attrib/baselines.py` | One rule per type on test-time evidence; the rule's training-split precision is its probability |
| (b) Probabilistic | `diag/attrib/baselines.py` | Per-type logistic regression on 29 evidence features (`diag/attrib/features.py`), Platt-calibrated |
| (c) LLM attributor | `diag/attrib/llm_attrib.py` | A lightweight LLM (cloud by default, or the local navigator model on Ollama) reads the failure trace. Prompts: zero / few-shot / evidence / few-shot + evidence. Readout: verbalised numbers or `true/false` token log-probs. Per-type Platt calibration |
| (d) Oracle replay | `diag/attrib/oracle.py` | Re-runs the navigator with each stage replaced by its ground-truth oracle (single-stage, and exact Shapley over all 7) |

Attribution inputs are test-time only. A test (`tests/test_attrib.py`) checks that features don't
change when every ground-truth field is removed from the episode. Evaluation uses failed episodes
with **scene-grouped 4-fold cross-validation**: an episode belongs to the fold of the scene the
robot is in. All fitting happens on the other folds: rule precisions, logistic regression, Platt
maps, and few-shot examples.
