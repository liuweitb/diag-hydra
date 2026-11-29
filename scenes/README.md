# Scene variants: how to review, edit and make them

A **scene variant** is the AWS small house rearranged the way people actually rearrange a home.
Furniture changes place inside a room (the bed against another wall, twin beds, the sofa turned to face
the TV), and **rooms change place in the house** (a dining room where the bedroom was, the bedroom in
the north alcove, the living room in the west wing).

The house is split into five fixed **regions** (`scenes/rooms.yaml`). Each variant gives every region a
room **function**:

| Region | Where | Function in the AWS house |
|---|---|---|
| `west_north` | west wing, north of the half-height partition wall (the TV wall) | bedroom |
| `west_south` | west wing, south of the partition | bedroom |
| `centre` | open-plan middle | living room |
| `alcove` | north alcove of the open plan | gym |
| `east` | east wing with the built-in kitchen counter | kitchen |

Functions: `bedroom`, `living_room`, `kitchen`, `gym`, `dining_room`, `office`. A variant is built
from two layers:

1. **Layouts** (`scenes/layouts.yaml`). Each function has a few hand-curated, named arrangements, and
   each layout says which region(s) it furnishes. For example, the bedroom has
   - `bed_west`, `bed_south`, `bed_faces_north` and `twin_beds` (whole west wing)
   - `north_half` (`west_north`) and `south_half` (`west_south`)
   - `alcove` (`alcove`)

   The dining room has `west_north`, `alcove` and `centre`. Every layout has to look like a real room.
2. **Variant specs** (`scenes/specs/<id>.yaml`). A spec picks at most one layout per function, and can
   add its own hand edits on top.

```yaml
id: v001
description: "dining room where the bedroom was; bedroom in the north alcove; gym south of the partition; sofa faces the TV"
layouts:                      # function: layout. Functions not listed keep their `base` layout if its regions are free
  bedroom: alcove
  dining_room: west_north
  gym: west_south
  living_room: sofa_faces_tv
ops:                          # optional extra edits, applied after the layouts
  - {op: move, model: Trash_01_001, x: -1.25, y: -0.4}
```

A spec is valid when:

- **every region is used by exactly one layout.** Above: `bedroom/alcove` takes the alcove, so the gym
  can't keep its base layout there and moves to `west_south`. `dining_room/west_north` takes the other
  half of the old bedroom. The kitchen keeps `base`.
- **bedroom, living room, kitchen and gym exist** (their furniture has to go somewhere). Dining room
  and office are optional.
- **no two layouts move the same furniture.** A layout brings its own room's furniture: `bedroom/alcove`
  moves the bed, nightstands, wardrobe and desk into the alcove. The room that used to be there must be
  placed somewhere else by its own layout.

You never edit the 1000-line world SDF by hand. `diag-scene build` applies the spec to the base world
and writes everything to `dataset/scenes/<id>/`:

| Output | What it is |
|---|---|
| `world.sdf` | The Gazebo world for this variant |
| `gt.json` | Ground truth: every object's ID, class, pose and room, what changed vs. the base, the `room_plan` (region -> function), and the check results (`issues`) |
| `preview.png` | Top-down map with real furniture footprints and the room of each region. **Look at it every time you edit.** |
| `map.pgm`, `map.yaml`, `tour.csv` | Occupancy map with the furniture at its new position, and the camera tour planned on it. `run_tour.sh` uses this map automatically |
| `hydra/backend/dsg.json` | The scene graph Hydra built by touring this variant (after step 6) |
| `summary.txt`, `summary.json`, `dsg.png` | How well that scene graph matches the variant's ground truth |

An object's `room` in `gt.json` is the function of its region *in this variant*. The DSG never moved,
but a TV that stays on the partition wall is in the `bedroom` in v000 and in the `dining_room` in v001.
Task instructions, the oracle scene graph and the error labels all use these per-variant rooms.

Only `scenes/` is tracked in git. `dataset/` is gitignored and can be regenerated at any time.

## The current suite (13 scenes)

`v000` is the unmodified house. `v001`–`v012` are curated room plans. Seven of them move at least one
room to another region; the others rearrange the furniture inside the rooms.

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


---

## 0. One-time setup

```bash
# from the repo root
uv sync                                   # Python env for the diag tools (needs uv: https://docs.astral.sh/uv/)
# The AWS world package provides the 3D models. If hydra_ws/src/aws_small_house is missing, clone it
# (it is NOT fetched by `git submodule update`):
git clone -b ros2 https://github.com/aws-robotics/aws-robomaker-small-house-world.git hydra_ws/src/aws_small_house
uv run pytest -q tests/test_scenes.py     # should print "... passed"
```

Steps 1–5 only need `uv`. ROS 2, Gazebo and Hydra are only needed for step 6 (building the scene
graph), which you can leave to whoever has the simulator set up.

## 1. Review what exists

```bash
uv run diag-scene layouts                 # furniture groups + every function's layouts and their regions
uv run diag-scene plans                   # every valid room plan: which room goes in which region
uv run diag-scene plans dining_room       # ... only those with a dining room
uv run diag-scene preview-layout --all    # each layout inside a full house -> dataset/layouts/<function>__<layout>.png
uv run diag-scene build --all             # every spec -> dataset/scenes/<id>/preview.png
```

`preview-layout` shows a layout inside a complete house. It fills the other regions with the first
problem-free room plan that uses the layout, and prints which plan it used. It zooms on the layout's
region; add `--full` for the whole house.

How to read a preview:

- Each region is shaded and labelled with its **room in this variant** (and the region id in brackets).
- Every object is drawn with its real **mesh footprint**. Grey = unchanged, blue = moved, green = added,
  olive = duplicated, purple = swapped. A dashed outline marks where a moved or removed object used to
  be, with an arrow to its new spot. A red x marks a removed object.
- The black **tick** on a piece of furniture points to its **front**: the foot of the bed, the seat of a
  chair, the doors of the wardrobe, the screen of the TV. Use it to check that chairs face their table,
  the bed's headboard is at the wall, and so on.
- The **orange line** is the camera tour, planned around this variant's furniture. The circles are the
  tour waypoints.
- A **red ring** marks an object with a problem, a **yellow ring** one with a note (see step 4).

When you review, ask: *would a person live like this?* Is the bed against a wall, is the desk in front
of a chair, can you walk to everything, does the TV face the sofa or the bed, does each room look like
what it is called? If a layout looks wrong, fix it in `scenes/layouts.yaml` (step 2). The fix then
applies to every variant that uses that layout.

## 2. Edit a layout or add a new one

A layout is a list of ops plus the regions it uses, under its function in `scenes/layouts.yaml`:

```yaml
layouts:
  bedroom:
    alcove:
      regions: [alcove]
      description: "bedroom moved to the north alcove: bed under the north windows, wardrobe on the west wall, desk on the east wall"
      ops:
        - {op: move, group: bed_set, x: 1.2, y: 4.36, yaw: 0}             # bed + both nightstands
        - {op: move, model: Wardrobe_01_001, x: -1.95, y: 4.6, yaw: 1.5708}
        - {op: move, group: study_set, x: 4.37, y: 4.4, yaw: 3.1416}      # desk + its chair
        - {op: move, model: Trash_01_002, x: 4.3, y: 3.45}
```

After every edit, preview just that layout and fix whatever the checks flag:

```bash
uv run diag-scene preview-layout bedroom/alcove            # add --full for the whole house
```

**Groups** (top of `layouts.yaml`) are furniture that belongs together: `bed_set` (bed + nightstands),
`study_set` (desk + chair), `sofa_set` (sofa + coffee table + carpet), `dining_set` (table + 4 chairs),
`balcony_set`, `gym_set`, `tv_set`. `move` with `group:` places the group's **first** member at x / y /
yaw. The other members keep their position relative to it, so the whole set turns with it. Things
resting on furniture always come along: the TV on its cabinet, the tableware on the table, the photo
frame on the nightstand, the tablet on the coffee table. You can add your own groups.

Rules for a good layout:

- **Furnish only its own regions, with its own room's furniture.** A bedroom layout moves the bedroom
  furniture and nothing else. Whatever stood in the region before belongs to another room, and that
  room's layout moves it out. If nothing does, the checks report it, e.g. *a bed does not belong in the
  dining room*.
- **Make it fit any region partner.** `diag-scene compose` combines layouts at random, so a layout must
  stay inside its regions.
- **A new region placement needs a home for the displaced room.** If you add, say, `gym/east`, check
  with `diag-scene plans gym` that some valid plan uses it, and preview it.
- **Big, coherent changes.** Move whole sets and change what the room looks like, rather than nudging a
  single chair by 30 cm.
- Give it a `description`. It shows up in `diag-scene layouts` and on the preview.
- To add a new room *function*, add it under `functions:` in `scenes/rooms.yaml`. Also list the
  furniture that belongs in it in `BELONGS_IN` in `diag/scenes/checks.py`.

Which furniture belongs where (`BELONGS_IN` in `diag/scenes/checks.py`; anything not listed fits
anywhere):

| Furniture | Allowed rooms |
|---|---|
| bed, nightstand, wardrobe | bedroom |
| fitness equipment, dumbbell rack | gym |
| corner sofa, coffee table | living room, office |
| armchair (`SofaB`) | living room, office, bedroom |
| dining table (`KitchenTable`) | kitchen, dining room, living room |
| desk | bedroom, office, living room, gym |
| TV cabinet | living room, bedroom, dining room, office |
| fridge | kitchen |

### Coordinates

Coordinates are in the Gazebo world frame, in metres: **x is east, y is north, yaw is in radians**
(0 = facing east, 1.5708 = north, 3.1416 = west, -1.5708 = south). Each object's pose is its model
origin, which is (within a few cm) the centre of its footprint for all furniture in this house. Useful numbers:

| Wall face | Position |
|---|---|
| west wing (`west_north`, `west_south`) | W x = -9.3, E x = -2.7, N y = 3.05, S y = -5.51 |
| west wing partition (half-height wall with the TV) | north face y = -1.40, south face y = -1.54, x in [-8.36, -3.88] |
| `centre` | S y = -5.51, W x = -2.46 (open to the west wing for y in [-2.8, 0.6]) |
| `alcove` | W x = -2.3, E x = 4.66, N y = 5.46 (windows along the whole north wall) |
| `east` | N y = 3.05, E x = 9.3, S y = -5.51 (front door at x 5.5–6.5) |

To put furniture against a wall, set its centre to *wall + half its depth + 2–3 cm*. The model frame
and size of each piece (front direction, see `diag-scene catalog`):

| Model | Size (model x × y) | Front | So, back against a wall facing… |
|---|---|---|---|
| Bed_01 | 2.04 × 2.00 | -y (headboard +y) | north wall: yaw 0 · south wall: 3.1416 · west wall: 1.5708 · east wall: -1.5708 |
| NightStand_01 | 0.73 × 0.47 | -y | same as the bed |
| Wardrobe_01 | 1.00 × 0.64 | -y | same as the bed |
| ReadingDesk_01 | 0.52 × 1.14 | +x | west wall: 0 · north wall: -1.5708 · south wall: 1.5708 · east wall: 3.1416 |
| TVCabinet_01 | 0.60 × 2.79 | +x | same as the desk |
| Refrigerator_01 | 1.04 × 0.83 | -y | same as the bed |
| ChairA_01 | 0.44 × 0.47 | -x (you sit facing -x) | facing a desk on the west: yaw 0 |
| ChairD_01, SofaB_01 (armchair) | 0.57 × 0.49, 0.72 × 0.84 | +x | facing east: yaw 0 |
| SofaC_01 (corner sofa) | 2.42 × 2.44 | seats face +x and -y (relative to yaw) | |

Other ways to get coordinates:

- `uv run diag-scene list-models` lists every object with its pose, room, group, and what it rests on.
  Add `--variant v003` for a built variant.
- Read positions off the 0.5 m grid of a preview.
- In the Gazebo GUI (needs the simulator, see step 6), drag an object and read x, y and yaw in the
  *Component Inspector*. Copy them into the layout. Do **not** save the world from Gazebo, because the
  YAML is the source of truth:

  ```bash
  source /opt/ros/jazzy/setup.bash && source hydra_ws/install/setup.bash
  ros2 launch hydra_aws_sim aws_small_house.launch.py world:=$PWD/dataset/scenes/v003/world.sdf \
      gui:=true run_hydra:=false drive:=false rviz:=false
  ```

### Ops

Ops are applied **in order** and refer to models by the names `list-models` prints, in the world as
it is after the previous ops.

| `op` | Fields | Effect |
|---|---|---|
| `move` | `model` or `group`; any of `x`, `y`, `z`, `yaw` (absolute) or `dx`, `dy`, `dz`, `dyaw` (relative) | Moves the object (or the group, by its first member). Omitted fields keep their value. Whatever rests on it comes along; `carry: false` moves only the named object |
| `remove` | `model` or `group` | Deletes it, together with whatever rests on it (`carry: false` leaves those floating, which is reported as a problem) |
| `add` | `uri` (from `diag-scene catalog`, e.g. `SofaB_01`); `x`, `y`, `yaw`; optional `z`, `name` | Adds a new object. `z` defaults to that model's usual height |
| `duplicate` | `model`; `x`, `y`, `yaw`; optional `name` | Adds a copy of an existing object (same model, same height, without what rests on it) |
| `swap` | `a`, `b` | Exchanges the x, y and yaw of two objects. Each keeps its own height |

New objects get names like `Trash_01_v003_4`. If you set `name` yourself, it must start with a known
model prefix such as `ChairA_`, `Trash_` or `Bed_`. That prefix determines the object's class and its
ground-truth semantic label.

## 3. Make a variant

Either write the spec by hand (copy one from `scenes/specs/` and change the layouts; `diag-scene plans`
shows which combinations are valid), or let the generator pick a seeded random room plan with no
problems:

```bash
uv run diag-scene compose v013 --seed 13                    # writes scenes/specs/v013.yaml
uv run diag-scene compose v014 --seed 14 --set bedroom=alcove --set dining_room=west_north
```

The same seed always gives the same spec. A composed spec is an ordinary spec file, so you can edit it
afterwards: swap a layout, or add `ops` such as removing the exercise ball or adding a trash can. Use
the next free number for the id. The file name must equal the `id`.

For navigation tasks the most useful variants move the targets of instructions between or within
rooms, or move whole rooms (stale scene graphs: "the table in the dining room" points somewhere else), add a second instance of a class (ambiguous instructions such as "the bed
in the bedroom" with twin beds), or remove something (missed detections).

## 4. Build and check

```bash
uv run diag-scene build v013              # or: build v013 v014, or build --all; --strict exits 1 on problems
```

Then **open `dataset/scenes/v013/preview.png`**. The checks run on the mesh footprints and have two
severities. `build` stops with a `SPEC ERROR` for mistakes it cannot apply at all, such as an unknown
model, group, layout or uri, a name that already exists, or an unknown op. It also stops when the
layouts don't form a valid room plan: a region used twice or not at all, or two layouts moving the same
furniture.

| Problem (must fix) | Meaning / fix |
|---|---|
| `intersects a wall, door or window` | Move it away from the wall, or check the yaw (a 2 m bed turned 90° is suddenly 2 m long the other way) |
| `overlaps <other>` | Two pieces of furniture occupy the same space at the same height. A lamp over a table or a TV on its cabinet doesn't count |
| `outside every room` | Off the house footprint |
| `floats at z = ...` | Nothing under it and no wall behind it. Its table/cabinet was moved or removed with `carry: false`, or a wall item was moved into the room |
| `can't be reached: no free floor within 0.6 m` | Boxed in by other furniture |
| `a bed does not belong in the dining room (west_north)` | Furniture left behind in a region that now has another function. Move it with its room's layout |
| `the house has no bedroom` | Bedroom, living room and kitchen must exist |
| `region ... can no longer be reached on foot`, `the entrance ... is blocked` | A doorway is blocked |
| `camera tour: no path from ... to ...` | The tour can't get through; Hydra would miss part of the house |

| Note (check, usually fine) | Meaning |
|---|---|
| `its back is ... m from the nearest wall` | Beds, nightstands, wardrobes, desks, TV cabinets, fridges and shoe racks normally stand against a wall |
| `is a built-in fixture` | Kitchen cabinets, range hood, AC units and lights are built in. Moving them means renovating |
| `... m from the camera tour: Hydra may not observe it` | It may be missing from the DSG. That is fine, but it then can't become stale-graph material |
| `camera tour waypoint ... is covered by furniture` | The rig stops next to the waypoint instead; usually fine |

## 5. Share it

```bash
git add scenes/layouts.yaml scenes/specs/v013.yaml && git commit -m "scene variant v013: ..."
```

Don't commit `dataset/`. Anyone can regenerate it with `uv run diag-scene build --all`. The tests in
`tests/test_scenes.py` build **every** layout and **every** spec, and fail if any of them has a problem.
Run `uv run pytest -q tests/test_scenes.py` before you push.

## 6. Build the scene graph (needs the simulator, about 6 min per variant)

```bash
source /opt/ros/jazzy/setup.bash && source hydra_ws/install/setup.bash
hydra_ws/src/hydra_aws_sim/scripts/run_variants.sh dataset/scenes/v013 [dataset/scenes/v014 ...]
uv run diag-scene verify-dsg v013          # or --all
```

This runs the camera tour on each variant in Gazebo without the GUI, planning on the variant's own
`map.yaml`. It saves Hydra's scene graph to `dataset/scenes/<id>/hydra/` and writes `summary.txt`,
`summary.json` and `dsg.png`. Variants that already have a scene graph are skipped; pass `--force` to
rebuild them. `verify-dsg` reports how many changed objects have a same-class node at their new spot,
and whether any removed object left a node behind.

If you change a spec or layout after its DSG was built, the next `diag-scene build` notices that the
world changed. It moves the old DSG and summary to `dataset/scenes/<id>/stale/<time>/`, so
`run_variants.sh` rebuilds it and nothing reads a scene graph of a different world.

`v000` is the unmodified house. Its world is byte-identical to the base world, so it reuses the
Step 0 reference run instead of being simulated again.

## Compare two variants

```bash
uv run diag-scene diff v000 v001          # moved (with distance and rooms), added, removed objects
```
