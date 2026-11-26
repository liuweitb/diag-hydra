# Scene variants: how to make and edit them

A **scene variant** is the AWS small house with some furniture moved, removed, added, duplicated, or
swapped. Each variant is described by one small YAML file, its **spec**, in `scenes/specs/`. You never
edit the 1000-line world SDF by hand. A script applies the spec to the base world and writes out:

| Output (in `dataset/scenes/<id>/`) | What it is |
|---|---|
| `world.sdf` | The Gazebo world for this variant |
| `gt.json` | Ground truth: every object's ID, class, pose, and room, plus what changed vs. the base |
| `preview.png` | Top-down map of the changes (check this every time you edit) |
| `hydra/backend/dsg.json` | The scene graph Hydra built by touring this variant (after step 5 below) |
| `summary.txt`, `summary.json`, `dsg.png` | How well that scene graph matches the variant's ground truth |

Only the specs (and `scenes/rooms.yaml`) are tracked in git. `dataset/` is gitignored and can be
regenerated from the specs at any time. **To share a variant, commit its `scenes/specs/<id>.yaml`.**

---

## 0. One-time setup

```bash
# from the repo root
uv sync                                   # Python env for the diag tools (needs uv: https://docs.astral.sh/uv/)
# The AWS world package provides the 3D models and the 2D map. If hydra_ws/src/aws_small_house is
# missing, clone it (it is NOT fetched by `git submodule update`):
git clone -b ros2 https://github.com/aws-robotics/aws-robomaker-small-house-world.git hydra_ws/src/aws_small_house
uv run pytest -q                          # should print "... passed"
```

Steps 1–4 only need `uv`. ROS 2, Gazebo, and Hydra are only needed for step 5 (building the scene graph),
which you can leave to whoever has the simulator set up.

## 1. Look at what is in the house

```bash
uv run diag-scene list-models             # every object: name, class, x, y, z, yaw, room, flags
uv run diag-scene list-models --variant v001   # same, for an already-built variant
uv run diag-scene catalog                 # models you can ADD (uri, class, default height)
uv run diag-scene rooms --plot rooms.png  # the 4 rooms and which objects are in each
```

`list-models` marks objects `movable` (small floor objects that are safe to put anywhere) and
`removable`. You may still edit other objects by hand; the tool will warn you if it looks wrong.

Coordinates are the Gazebo world frame in metres: **x is east, y is north, and yaw is in radians**
(0 = facing east, 1.57 = north). The house spans about x ∈ [-9.4, 9.5], y ∈ [-5.6, 5.5].
The rooms (from `scenes/rooms.yaml`) are:

| Room | Area |
|---|---|
| `bedroom` | West wing, x < -2.45 |
| `living_room` | Centre, -2.45 < x < 4.85 and y < 2.0 |
| `gym` | North centre, -2.45 < x < 4.85 and y > 2.0 (fitness equipment, balcony table) |
| `kitchen` | East, x > 4.85 (dining table, fridge, counters) |

Easiest way to pick coordinates: open `rooms.png` (or any `preview.png`). It has a 1 m grid.

## 2. Write a spec

Create `scenes/specs/<id>.yaml`. The file name must equal the `id`. Use the next free number
(`v003`, `v004`, ...). Example:

```yaml
id: v003
description: "sofa removed; dumbbell moved to the bedroom; extra chair in the kitchen"
ops:
  - {op: remove,    model: SofaC_01_001}
  - {op: move,      model: Dumbbell_01_001, x: -5.0, y: -3.0, yaw: 0}
  - {op: duplicate, model: ChairA_01_001, x: 8.0, y: 1.0, yaw: 3.14}
```

Operations are applied **in order**. Each one refers to models by the names `list-models` prints.

| `op` | Fields | Effect |
|---|---|---|
| `move` | `model`; any of `x`, `y`, `z`, `yaw` (absolute) or `dx`, `dy`, `dz`, `dyaw` (relative) | Changes the pose. Omitted fields keep their value. |
| `remove` | `model` | Deletes the object from the world |
| `add` | `uri` (from `catalog`, e.g. `Trash_01`); `x`, `y`, `yaw`; optional `z`, `name` | Adds a new object. `z` defaults to that model's usual height. |
| `duplicate` | `model`; `x`, `y`, `yaw`; optional `name` | Adds a copy of an existing object (same model, same height) |
| `swap` | `a`, `b` | Exchanges the x, y, and yaw of two objects. Each keeps its own height. |

Names of new objects are generated automatically (`Trash_01_v003_1`, ...). If you set `name`
yourself, it must start with a known model prefix such as `ChairA_`, `Trash_`, or `Ball_`. That prefix
determines the object's class and its ground-truth semantic label.

Or let the generator write a random spec and then edit it:

```bash
uv run diag-scene random v004 --seed 4                     # 2 move, 1 remove, 1 add, 1 duplicate, 1 swap
uv run diag-scene random v005 --seed 5 --moves 4 --removes 0 --swaps 2
```

The same seed always gives the same spec. A random spec is an ordinary spec file, so you can edit
it afterwards. If you do, update `description` and leave `seed` as a note of where it came from.

## 3. Build and check it

```bash
uv run diag-scene build v003              # or: build v003 v004, or build --all
```

Then **open `dataset/scenes/v003/preview.png`**. Moved objects have an arrow from the old position,
added objects are green, duplicated ones olive, swapped ones purple, and removed ones a red X.

`build` stops with a `SPEC ERROR` for mistakes it cannot apply: unknown model name, unknown uri, a
name that already exists, or an unknown op. It prints a `WARNING` for placements that will probably
look wrong in simulation:

| Warning | Meaning / fix |
|---|---|
| `outside every room polygon` | Off the house footprint. Fix the coordinates. |
| `within 0.25 m of a wall/static obstacle` | Probably inside a wall or another piece of furniture. Move it out. |
| `... m from <other object> (overlap?)` | Two objects less than 0.6 m apart. Fine for a chair next to a table; bad if they intersect. |
| `... m from the camera tour path` | The camera flies at 1 m height along the orange line and would pass through the object. Keep at least 0.4 m away. |
| `z = ... m, not a floor object: is it floating?` | You moved a wall-mounted or shelf object (lights, paintings, vase) onto open floor |
| `X rests on it and was not moved: it will float` | You moved or removed a table/cabinet that holds something (tablet, tableware, picture frames, TV). Move or remove those too. |

Warnings don't stop the build. Fix them unless you are sure the placement is fine.

Things to keep in mind:

- Prefer floor objects (chairs, trash cans, the exercise ball, the dumbbell, the balcony table).
  Lights (`LightC`, `Chandelier`) hang at 2 m, paintings are on walls, and the vase is on a shelf.
- The 2D map in the preview still shows furniture at its **original** position, so a gray blob can be
  something you just removed.
- Object poses are the model origins, which are roughly but not exactly the object centres.
- For navigation tasks, the most useful changes move objects **between rooms** or make an
  instruction ambiguous, e.g. a second trash can or chair in the same room.

### Optional: look at it in Gazebo

If you have ROS 2 Jazzy and Gazebo set up and `hydra_ws` built (see the main README):

```bash
source /opt/ros/jazzy/setup.bash && source hydra_ws/install/setup.bash
ros2 launch hydra_aws_sim aws_small_house.launch.yaml world:=$PWD/dataset/scenes/v003/world.sdf \
    gui:=true run_hydra:=false drive:=false rviz:=false
```

You can also drag objects around in the Gazebo GUI and read the new pose in the right-hand
*Component Inspector*. Copy x, y, and yaw into the spec. Do **not** save the world from Gazebo:
the spec is the source of truth.

## 4. Share it

```bash
git add scenes/specs/v003.yaml && git commit -m "scene variant v003: ..."
```

Don't commit `dataset/`. Anyone can regenerate it with `uv run diag-scene build --all`.

## 5. Build the scene graph (needs the simulator, ~6 min per variant)

```bash
source /opt/ros/jazzy/setup.bash && source hydra_ws/install/setup.bash
hydra_ws/src/hydra_aws_sim/scripts/run_variants.sh dataset/scenes/v003 [dataset/scenes/v004 ...]
```

This runs the camera tour on each variant in Gazebo without the GUI, saves Hydra's scene graph to
`dataset/scenes/<id>/hydra/`, and writes `summary.txt` / `summary.json` / `dsg.png`.
Variants that already have a scene graph are skipped; pass `--force` to rebuild them. The summary
lists the detected objects per class vs. this variant's ground truth, and which ground-truth rooms
each Hydra room covers.

Then check that Hydra actually captured your edits:

```bash
uv run diag-scene verify-dsg v003          # or --all
```

It reports how many moved/added/duplicated/swapped objects have a same-class node at their new spot,
and whether any removed object left a node behind. A changed object that wasn't detected is not an
error, but it can't produce a stale-graph task.

`v000` is the unmodified house. Its world is byte-identical to the base world, so it reuses the
Step 0 reference run instead of being simulated again.

## Compare two variants

```bash
uv run diag-scene diff v000 v001          # moved (with distance and rooms), added, removed objects
```
