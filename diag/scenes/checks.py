"""Feasibility / realism checks for a scene variant, on the mesh footprints (see geometry.py).

Two severities:

* **problem**: physically impossible or breaks data collection. The object intersects a wall or
  another object, is outside the house, floats, blocks a room or the entrance, or the camera tour can't
  be planned. `diag-scene build --strict` and `diag-scene compose` reject these.
* **note**: possible but questionable. Furniture that belongs against a wall stands free, a built-in
  fixture was moved, a changed object is far from the camera tour (Hydra may not observe it), or a tour
  waypoint is covered by furniture.

Only objects the variant changed are checked individually (the base house has a few intended overlaps,
e.g. the counter top on the kitchen cabinet). Floating objects and reachability are compared against
the base house so only regressions are reported.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
from matplotlib.path import Path
from scipy import ndimage

from diag.scenes import geometry as G
from diag.scenes import sdf
from diag.scenes.rooms import Room, room_of

# Front direction of a model in its own frame (the side you use it from). Read off the base house:
# the bed's headboard is at +y, a ChairA is sat on facing -x, a ChairD facing +x, ...
FRONT = {
    "Bed": (0, -1), "NightStand": (0, -1), "Wardrobe": (0, -1), "ReadingDesk": (1, 0), "TVCabinet": (1, 0),
    "Refrigerator": (0, -1), "ShoeRack": (0, 1), "ChairA": (-1, 0), "ChairD": (1, 0), "TV": (-1, 0),
    "SofaB": (1, 0),
}
# furniture that normally stands with its back against a wall
WALL_BACKED = ("Bed", "NightStand", "Wardrobe", "ReadingDesk", "TVCabinet", "Refrigerator", "ShoeRack")
# hung on a wall: must stay within reach of a wall
WALL_MOUNTED = ("Portrait", "DeskPortrait", "Board", "LightC", "AirconditionerA", "AirconditionerB",
                "KitchenUtensils", "Vase", "SeasoningBox", "TV")
CEILING = ("Chandelier",)
# built in: moving them means renovating the house
FIXED = ("KitchenCabinet", "CookingBench", "Rangehood", "AirconditionerA", "AirconditionerB", "LightC", "Chandelier")
# Which room functions a piece of furniture belongs in (by model prefix; anything not listed fits
# anywhere). Used to catch a bed left behind in what is now the dining room.
BELONGS_IN = {
    "Bed": ("bedroom",), "NightStand": ("bedroom",), "Wardrobe": ("bedroom",),
    "FitnessEquipment": ("gym",), "Dumbbell": ("gym",),
    "SofaC": ("living_room", "office"), "SofaB": ("living_room", "office", "bedroom"),
    "CoffeeTable": ("living_room", "office"),
    "KitchenTable": ("kitchen", "dining_room", "living_room"),
    "ReadingDesk": ("bedroom", "office", "living_room", "gym"),
    "TVCabinet": ("living_room", "bedroom", "dining_room", "office"),
    "Refrigerator": ("kitchen",),
}
REQUIRED_FUNCTIONS = ("bedroom", "living_room", "kitchen")
ENTRANCE = (6.0, -4.9)          # just inside the front door (Door_01_001, kitchen south wall)
BACK_TO_WALL_MAX = 0.3          # m between a wall-backed object's back and the wall
COVERAGE_MAX = 3.0              # m from the planned camera path before Hydra may miss an object
WAYPOINT_SNAP_MAX = 1.0         # m a tour waypoint may be displaced by furniture
MIN_AREA = 0.004                # m^2 of overlap that counts (a few cells; touching is fine)
REACH = 0.6                     # m: free floor must be this close to a piece of furniture


@dataclasses.dataclass
class Issue:
    severity: str           # "problem" | "note"
    obj: str | None
    msg: str

    def __str__(self):
        return f"{self.obj}: {self.msg}" if self.obj else self.msg

    def as_dict(self):
        return dataclasses.asdict(self)


def prefix(name: str) -> str:
    from diag.scenes.variant import model_prefix

    return model_prefix(name) or ""


def front_prefix(name: str) -> str | None:
    best = None
    for p in FRONT:
        if name.startswith(p) and (best is None or len(p) > len(best)):
            best = p
    return best


def _is(name, prefixes) -> bool:
    return name.startswith(prefixes)


def front_world(m) -> tuple[float, float] | None:
    p = front_prefix(m.name)
    if p is None:
        return None
    fx, fy = FRONT[p]
    c, s = math.cos(m.yaw), math.sin(m.yaw)
    return (c * fx - s * fy, s * fx + c * fy)


def back_wall_distance(m, house: G.House) -> float:
    """Mean distance from the back edge of the model's (local) bounding box to the nearest wall."""
    p = front_prefix(m.name)
    t = G.local_tris(m.uri)[..., :2].reshape(-1, 2)
    (x0, y0), (x1, y1) = t.min(0), t.max(0)
    bx, by = -FRONT[p][0], -FRONT[p][1]
    s = np.linspace(0.1, 0.9, 9)
    if bx:
        pts = np.c_[np.full(9, x1 if bx > 0 else x0), y0 + s * (y1 - y0)]
    else:
        pts = np.c_[x0 + s * (x1 - x0), np.full(9, y1 if by > 0 else y0)]
    T = G.rpy_matrix(*m.pose)
    w = (np.c_[pts, np.zeros(9), np.ones(9)] @ T.T)[:, :2]
    return float(np.mean([house.wall_dist[house.grid.to_cell(q)] for q in w]))


def _room_masks(house: G.House, rooms: list[Room]) -> dict[str, np.ndarray]:
    key = tuple((r.region or r.id, r.polygon.tobytes()) for r in rooms)
    cache = house.__dict__.setdefault("_room_masks", {})
    if key not in cache:
        H, W = house.grid.shape
        rr, cc = np.mgrid[0:H, 0:W]
        xy = np.c_[(cc.ravel() + 0.5) * house.grid.res + house.grid.origin[0],
                   (H - 1 - rr.ravel() + 0.5) * house.grid.res + house.grid.origin[1]]
        cache[key] = {(r.region or r.id): Path(r.polygon).contains_points(xy).reshape(H, W) for r in rooms}
    return cache[key]


def walkable(house: G.House, models) -> np.ndarray:
    """Floor a person can stand on and that is connected to the entrance."""
    occ = house.occupancy(models, band=(0.05, 2.0))
    free = ndimage.distance_transform_edt(~occ) * house.grid.res >= G.WALK_CLEARANCE
    lab, _ = ndimage.label(free)
    r, c = house.grid.to_cell(ENTRANCE)
    if lab[r, c] == 0:       # entrance itself blocked: fall back to the largest free region
        counts = np.bincount(lab.ravel())
        counts[0] = 0
        return lab == np.argmax(counts)
    return lab == lab[r, c]


def floating(models, fps, sup, house) -> set[str]:
    """Objects off the floor with nothing under them and no wall to hang on."""
    out = set()
    for m in models:
        fp = fps.get(m.name)
        if fp is None or fp.zmin < 0.25 or _is(m.name, CEILING) or m.name in sup:
            continue
        if house.wall_dist[house.grid.to_cell(m.xy)] > 0.25:
            out.add(m.name)
    return out


def check_variant(gt: dict, text: str, base_text: str, house: G.House, rooms: list[Room],
                  tour: G.TourPlan) -> list[Issue]:
    from diag.scenes.variant import support_map, tour_waypoints

    cell = house.grid.res ** 2
    issues: list[Issue] = []
    models = [m for m in sdf.parse_models(text) if not G.is_structure(m.name)]
    base_models = [m for m in sdf.parse_models(base_text) if not G.is_structure(m.name)]
    by = {m.name: m for m in models}
    objs = [m for m in models if m.is_object or m.cls == "carpet"]
    fps = house.footprints(objs)
    sup = support_map(objs, house)
    status = {o["id"]: o["status"] for o in gt["objects"]}
    changed = [n for n, s in status.items() if s != "unchanged"]
    core_cache: dict[str, np.ndarray] = {}

    def core(n):      # footprint shrunk by one cell: objects may touch walls / each other
        if n not in core_cache:
            core_cache[n] = ndimage.binary_erosion(fps[n].mask)
        return core_cache[n]

    walk = walkable(house, models)
    for n in changed:
        m = by[n]
        fp = fps.get(n)
        if room_of(m.xy, rooms) is None:
            issues.append(Issue("problem", n, f"outside every room at ({m.xy[0]:.2f}, {m.xy[1]:.2f})"))
        if _is(n, FIXED):
            issues.append(Issue("note", n, "is a built-in fixture (moving it means renovating)"))
        if fp is None:
            continue
        flat = fp.zmax < 0.03                    # carpets
        hangs = _is(n, WALL_MOUNTED) or _is(n, CEILING)
        if not flat and not hangs:
            c = core(n)
            hit = float((c & (house.structure | house.outside)).sum() * cell)
            if hit > MIN_AREA:
                issues.append(Issue("problem", n, f"intersects a wall, door or window ({hit:.2f} m²)"))
        if not flat and not _is(n, CEILING):
            for p, fq in fps.items():
                if p == n or fq.zmax < 0.03 or _is(p, CEILING) or (p in changed and p < n):
                    continue
                if sup.get(p) == n or sup.get(n) == p:
                    continue
                if min(fp.zmax, fq.zmax) - max(fp.zmin, fq.zmin) <= 0.03:
                    continue
                a = float((core(n) & core(p)).sum() * cell)
                if a > MIN_AREA:
                    issues.append(Issue("problem", n, f"overlaps {p} ({a:.2f} m²)"))
        if _is(n, WALL_BACKED) and n not in sup and front_prefix(n):
            d = back_wall_distance(m, house)
            if d > BACK_TO_WALL_MAX:
                issues.append(Issue("note", n, f"its back is {d:.2f} m from the nearest wall "
                                               f"(this furniture normally stands against a wall)"))
        if not flat and not hangs and n not in sup:
            near = ndimage.binary_dilation(fp.mask, iterations=int(REACH / house.grid.res))
            if not (near & walk).any():
                issues.append(Issue("problem", n, f"can't be reached: no free floor within {REACH} m of it"))
        d = G.segment_distance(m.xy, tour.path)
        if d > COVERAGE_MAX:
            issues.append(Issue("note", n, f"{d:.1f} m from the camera tour: Hydra may not observe it"))

    names = {r.id: r.name for r in rooms}
    for m in objs:
        fit = next((v for k, v in BELONGS_IN.items() if m.name.startswith(k)), None)
        rid = room_of(m.xy, rooms)
        if fit and rid is not None and rid not in fit:
            region = next((r.region for r in rooms if r.contains(m.xy)), "")
            issues.append(Issue("problem", m.name, f"a {m.cls} does not belong in the {names[rid]} ({region}); "
                                                   f"move it with its room's layout"))
    present = {r.id for r in rooms}
    for f in REQUIRED_FUNCTIONS:
        if f not in present:
            issues.append(Issue("problem", None, f"the house has no {f.replace('_', ' ')}"))

    base_objs = [m for m in base_models if m.is_object or m.cls == "carpet"]
    base_fps = house.footprints(base_objs)
    newly = floating(objs, fps, sup, house) - floating(base_objs, base_fps, support_map(base_objs, house), house)
    for n in sorted(newly):
        issues.append(Issue("problem", n, f"floats at z = {by[n].pose[2]:.2f} m: nothing under it and no wall "
                                          f"behind it (was what it stood on moved or removed?)"))

    r, c = house.grid.to_cell(ENTRANCE)
    if not walk[r, c]:
        issues.append(Issue("problem", None, "the entrance (front door, kitchen south wall) is blocked"))
    masks = _room_masks(house, rooms)
    base_walk = house.__dict__.get("_base_walk")
    if base_walk is None:
        base_walk = house.__dict__["_base_walk"] = walkable(house, base_models)
    for rid, rm in masks.items():
        if (rm & base_walk).any() and not (rm & walk).any():
            issues.append(Issue("problem", None, f"region {rid} can no longer be reached on foot"))

    for a, b in tour.failed:
        issues.append(Issue("problem", None, f"camera tour: no path from {tuple(round(v, 2) for v in a)} "
                                             f"to {tuple(round(v, 2) for v in b)}"))
    for wp, (_, d) in zip(tour_waypoints(), tour.snapped):
        if d > WAYPOINT_SNAP_MAX:
            issues.append(Issue("note", None, f"camera tour waypoint {tuple(wp)} is covered by furniture; "
                                              f"the rig stops {d:.1f} m away"))
    return issues
