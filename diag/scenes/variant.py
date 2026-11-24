"""Scene variants of the small house: spec -> world SDF + ground truth.

A variant is a YAML spec holding an ordered list of edit operations applied to the base world:

    id: v001
    description: free text
    seed: 1                      # only informational for hand-written specs
    ops:
      - {op: move,      model: ChairA_01_005, x: -7.5, y: 1.2, yaw: 0.5}     # absolute (omit = keep)
      - {op: move,      model: Trash_01_001, dx: 0.5, dy: -1.0}             # or relative
      - {op: remove,    model: SofaC_01_001}
      - {op: add,       uri: Vase_01, x: 1.0, y: -3.0, yaw: 0}              # name optional (auto)
      - {op: duplicate, model: ChairD_01_001, x: 0.0, y: 4.5, yaw: 1.57}     # name optional (auto)
      - {op: swap,      a: Dumbbell_01_001, b: Trash_01_002}                # exchange x, y, yaw

Operations refer to models by their name in the *current* world (after the previous ops).
"""
from __future__ import annotations

import copy
import csv
import json
import math
import pathlib

import numpy as np
import yaml

from diag.paths import (AWS_MODELS, BASE_WORLD, MAP_YAML, REPO, SCENES_DIR, SPECS_DIR, VARIANTS_OUT, labels)
from diag.scenes import sdf
from diag.scenes.rooms import Room, load_rooms, room_of

# --- which models the random generator may touch -------------------------------------------------
# Floor-standing (z ~ 0), small/medium objects: safe to move anywhere on the floor.
# NOT movable: LightC (wall light, z = 2 m), Vase (on a shelf, z = 1.6 m), tables/cabinets that carry
# other objects (see `dependents`), wall art, fixed kitchen units.
MOVABLE_PREFIXES = ("ChairA", "ChairD", "Trash", "Ball", "Dumbbell", "BalconyTable")
# Swaps exchange two of these (similar footprint, so neither ends up inside other furniture).
SWAPPABLE_PREFIXES = ("ChairA", "ChairD", "Trash", "Ball", "Dumbbell")
# Removing these is plausible (people do take out sofas / TVs). Hosts of other objects are still
# filtered out by `dependents` in the random generator.
REMOVABLE_PREFIXES = MOVABLE_PREFIXES + ("SofaC", "TV", "NightStand", "ReadingDesk", "FitnessEquipment",
                                         "Wardrobe", "Refrigerator")
# Models that can be added from the AWS catalogue (uri suffix after aws_robomaker_residential_).
ADDABLE = ("ChairA_01", "ChairD_01", "Trash_01", "Ball_01", "Dumbbell_01", "BalconyTable_01")

REFERENCE_TOUR = SCENES_DIR / "reference_tour.csv"
MIN_OBJECT_SPACING = 0.6   # m between a placed object and any other object (warning below this)
MIN_WALL_CLEARANCE = 0.25  # m from occupied cells of the 2D map
MIN_TOUR_CLEARANCE = 0.4   # m from the reference camera path (rig flies at z = 1 m)


def dependents(host, models, radius=0.7, dz_min=0.2, dz_max=1.2) -> list[str]:
    """Objects that probably rest on `host` (close in xy, a little higher). Moving/removing the host
    would leave them floating. Wall art / ceiling lights far above (> dz_max) are not counted."""
    out = []
    for o in models:
        if o.name != host.name and o.is_object and math.dist(o.xy, host.xy) < radius \
                and dz_min < o.pose[2] - host.pose[2] < dz_max:
            out.append(o.name)
    return out


def model_prefix(name: str) -> str | None:
    best = None
    for p in labels.MODEL_TO_LABEL:
        if name.startswith(p) and (best is None or len(p) > len(best)):
            best = p
    return best


def full_uri(uri: str) -> str:
    return uri if uri.startswith(sdf.URI_PREFIX) else sdf.URI_PREFIX + uri


def short_uri(uri: str) -> str:
    return uri[len(sdf.URI_PREFIX):] if uri.startswith(sdf.URI_PREFIX) else uri


# --- spec I/O ------------------------------------------------------------------------------------
def spec_path(spec_id_or_path: str) -> pathlib.Path:
    p = pathlib.Path(spec_id_or_path)
    if p.suffix in (".yaml", ".yml") and p.exists():
        return p
    return SPECS_DIR / f"{spec_id_or_path}.yaml"


def load_spec(spec_id_or_path: str) -> dict:
    p = spec_path(spec_id_or_path)
    spec = yaml.safe_load(open(p)) or {}
    spec.setdefault("id", p.stem)
    spec.setdefault("ops", [])
    spec.setdefault("description", "")
    if spec["id"] != p.stem:
        raise ValueError(f"{p}: id {spec['id']!r} must match the file name {p.stem!r}")
    return spec


def dump_spec(spec: dict, path: pathlib.Path) -> None:
    """Write a spec with one flow-style line per op (easy to read and hand-edit)."""
    lines = [f"id: {spec['id']}", f"description: {json.dumps(spec.get('description', ''))}"]
    if spec.get("seed") is not None:
        lines.append(f"seed: {spec['seed']}")
    lines.append("ops:" if spec["ops"] else "ops: []")
    for op in spec["ops"]:
        items = ", ".join(f"{k}: {_fmt(v)}" for k, v in op.items())
        lines.append(f"  - {{{items}}}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.3f}".rstrip("0").rstrip(".") if v != 0 else "0"
    return str(v)


# --- applying a spec -----------------------------------------------------------------------------
class SpecError(ValueError):
    pass


def _find(models, name, op_i):
    for m in models:
        if m.name == name:
            return m
    raise SpecError(f"op {op_i}: no active model named {name!r} (use `diag-scene list-models`)")


def _new_pose(base_pose, op):
    pose = list(base_pose)
    for i, k in enumerate(("x", "y", "z")):
        if k in op:
            pose[i] = float(op[k])
        if "d" + k in op:
            pose[i] += float(op["d" + k])
    if "yaw" in op:
        pose[5] = float(op["yaw"])
    if "dyaw" in op:
        pose[5] = sdf.yaw_wrap(pose[5] + float(op["dyaw"]))
    return pose


def _default_z(models, uri):
    zs = [m.pose[2] for m in models if m.uri == uri]
    return zs[0] if zs else 0.0


def apply_spec(spec: dict, base_text: str) -> tuple[str, list[dict]]:
    """Apply the spec's ops in order. Returns (world text, list of change records)."""
    text = base_text
    changes = []
    n_new = 0
    for i, op in enumerate(spec["ops"]):
        models = sdf.parse_models(text)
        names = {m.name for m in models}
        kind = op.get("op")
        if kind == "move":
            m = _find(models, op["model"], i)
            pose = _new_pose(m.pose, op)
            text = sdf.set_pose(text, m, pose)
            changes.append(dict(op="move", id=m.name, before=m.pose, after=pose))
        elif kind == "remove":
            m = _find(models, op["model"], i)
            text = sdf.remove_model(text, m)
            changes.append(dict(op="remove", id=m.name, before=m.pose, after=None))
        elif kind in ("add", "duplicate"):
            if kind == "add":
                uri = full_uri(op["uri"])
                if not (AWS_MODELS / uri).exists():
                    raise SpecError(f"op {i}: unknown model uri {uri!r} (use `diag-scene catalog`)")
                src = None
                base = [0.0, 0.0, _default_z(models, uri), 0.0, 0.0, 0.0]
            else:
                src = _find(models, op["model"], i)
                uri, base = src.uri, list(src.pose)
            n_new += 1
            name = op.get("name") or f"{short_uri(uri)}_{spec['id']}_{n_new}"
            if name in names:
                raise SpecError(f"op {i}: model name {name!r} already exists")
            if sdf.label_for_model(name) is None:
                raise SpecError(f"op {i}: name {name!r} must start with a known model prefix, e.g. "
                                f"{short_uri(uri)}_...")
            pose = _new_pose(base, op)
            text = sdf.add_model(text, name, uri, pose)
            changes.append(dict(op=kind, id=name, source=src.name if src else None, before=None, after=pose))
        elif kind == "swap":
            a, b = _find(models, op["a"], i), _find(models, op["b"], i)
            # exchange x, y, yaw; each keeps its own z (wall height / table height)
            pa = [b.pose[0], b.pose[1], a.pose[2], a.pose[3], a.pose[4], b.pose[5]]
            pb = [a.pose[0], a.pose[1], b.pose[2], b.pose[3], b.pose[4], a.pose[5]]
            text = sdf.set_pose(text, a, pa)
            text = sdf.set_pose(text, _find(sdf.parse_models(text), b.name, i), pb)  # spans shifted
            changes.append(dict(op="swap", id=a.name, other=b.name, before=a.pose, after=pa))
            changes.append(dict(op="swap", id=b.name, other=a.name, before=b.pose, after=pb))
        else:
            raise SpecError(f"op {i}: unknown op {kind!r} (move | remove | add | duplicate | swap)")
    return text, changes


# --- ground truth --------------------------------------------------------------------------------
def gt_objects(text: str, rooms: list[Room]) -> list[dict]:
    out = []
    for m in sdf.parse_models(text):
        if not m.is_object:
            continue
        out.append(dict(id=m.name, cls=m.cls, label=m.label, uri=short_uri(m.uri),
                        pose=[round(v, 6) for v in m.pose], room=room_of(m.xy, rooms)))
    return out


def build_ground_truth(spec: dict, text: str, changes: list[dict], rooms: list[Room], base_text: str) -> dict:
    objs = gt_objects(text, rooms)
    base_objs = {o["id"]: o for o in gt_objects(base_text, rooms)}
    status = {}
    for c in changes:
        status[c["id"]] = {"move": "moved", "swap": "swapped", "add": "added",
                           "duplicate": "duplicated", "remove": "removed"}[c["op"]]
    for o in objs:
        o["status"] = status.get(o["id"], "unchanged")
        if o["id"] in base_objs and o["status"] != "unchanged":
            o["base_pose"] = base_objs[o["id"]]["pose"]
            o["base_room"] = base_objs[o["id"]]["room"]
    ids = {o["id"] for o in objs}
    removed = [dict(base_objs[k], status="removed") for k in base_objs if k not in ids]
    return dict(
        variant=spec["id"], description=spec.get("description", ""), seed=spec.get("seed"),
        base_world=str(BASE_WORLD.relative_to(REPO)),
        rooms=[dict(id=r.id, name=r.name, polygon=r.polygon.tolist()) for r in rooms],
        objects=objs, removed=removed, changes=changes,
    )


def diff_gt(a: dict, b: dict, move_thresh: float = 0.05) -> list[dict]:
    """Object-level differences going from variant a to variant b (by model id)."""
    ao, bo = {o["id"]: o for o in a["objects"]}, {o["id"]: o for o in b["objects"]}
    out = []
    for k in sorted(ao.keys() | bo.keys()):
        if k not in bo:
            out.append(dict(id=k, change="removed", cls=ao[k]["cls"], room_a=ao[k]["room"]))
        elif k not in ao:
            out.append(dict(id=k, change="added", cls=bo[k]["cls"], room_b=bo[k]["room"]))
        else:
            d = float(np.hypot(ao[k]["pose"][0] - bo[k]["pose"][0], ao[k]["pose"][1] - bo[k]["pose"][1]))
            if d > move_thresh:
                out.append(dict(id=k, change="moved", cls=ao[k]["cls"], dist=round(d, 3),
                                room_a=ao[k]["room"], room_b=bo[k]["room"]))
    return out


# --- placement checks ----------------------------------------------------------------------------
class FreeSpace:
    """2D-map clearance + reference tour path, used to validate and sample object placements."""

    def __init__(self, map_yaml=MAP_YAML, tour_csv=REFERENCE_TOUR):
        from PIL import Image
        from scipy import ndimage

        info = yaml.safe_load(open(map_yaml))
        img = np.array(Image.open(pathlib.Path(map_yaml).parent / info["image"]))
        self.img, self.res, self.origin = img, info["resolution"], info["origin"]
        free = (255 - img.astype(float)) / 255.0 < info["free_thresh"]
        self.dist = ndimage.distance_transform_edt(free) * self.res
        self.tour = None
        if pathlib.Path(tour_csv).exists():
            self.tour = np.array([[float(r["x"]), float(r["y"])] for r in csv.DictReader(open(tour_csv))])

    def clearance(self, xy) -> float:
        c = int((xy[0] - self.origin[0]) / self.res)
        r = self.img.shape[0] - 1 - int((xy[1] - self.origin[1]) / self.res)
        if not (0 <= r < self.img.shape[0] and 0 <= c < self.img.shape[1]):
            return 0.0
        return float(self.dist[r, c])

    def tour_distance(self, xy) -> float:
        if self.tour is None or len(self.tour) < 2:
            return math.inf
        p, a, b = np.asarray(xy[:2]), self.tour[:-1], self.tour[1:]
        ab = b - a
        t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
        return float(np.min(np.linalg.norm(a + t[:, None] * ab - p, axis=1)))


def check_placements(gt: dict, rooms: list[Room], fs: FreeSpace, base_text: str | None = None) -> list[str]:
    """Warnings for objects the spec placed somewhere questionable (does not raise)."""
    warns = []
    objs = gt["objects"]
    partner = {c["id"]: c["other"] for c in gt["changes"] if c["op"] == "swap"}
    for o in objs:
        if o["status"] in ("unchanged", "removed"):
            continue
        xy = o["pose"][:2]
        if o["room"] is None:
            warns.append(f"{o['id']}: outside every room polygon at {np.round(xy, 2).tolist()}")
        # the 2D map still contains every object's *base* footprint, so for a swap the cells under the
        # new spot are the partner's old footprint: the clearance test is meaningless there
        if o["status"] != "swapped" and fs.clearance(xy) < MIN_WALL_CLEARANCE:
            warns.append(f"{o['id']}: within {MIN_WALL_CLEARANCE} m of a wall/static obstacle in the 2D map "
                         f"(clearance {fs.clearance(xy):.2f} m)")
        if fs.tour_distance(xy) < MIN_TOUR_CLEARANCE:
            warns.append(f"{o['id']}: {fs.tour_distance(xy):.2f} m from the camera tour path "
                         f"(the rig may fly through it)")
        if o["pose"][2] > 0.5 and o["status"] in ("moved", "added", "duplicated"):
            warns.append(f"{o['id']}: z = {o['pose'][2]:.2f} m, not a floor object: is it floating?")
        for p in objs:
            if p["id"] not in (o["id"], partner.get(o["id"])):
                d = math.dist(xy, p["pose"][:2])
                if d < MIN_OBJECT_SPACING:
                    warns.append(f"{o['id']}: {d:.2f} m from {p['id']} (overlap?)")
    if base_text is not None:   # moved/removed objects that were carrying something
        base_models = [m for m in sdf.parse_models(base_text) if m.is_object]
        touched = {c["id"] for c in gt["changes"] if c["op"] in ("move", "remove", "swap")}
        for m in base_models:
            if m.name in touched:
                for dep in dependents(m, base_models):
                    if dep not in touched:
                        warns.append(f"{m.name}: {dep} rests on it and was not moved: it will float")
    return warns


# --- random generation ---------------------------------------------------------------------------
def _sample_xy(rng, rooms, fs, occupied, room_id=None, tries=2000):
    cands = [r for r in rooms if room_id is None or r.id == room_id]
    for _ in range(tries):
        r = cands[rng.integers(len(cands))]
        lo, hi = r.polygon.min(0), r.polygon.max(0)
        xy = rng.uniform(lo, hi)
        if not r.contains(xy) or fs.clearance(xy) < 0.45:
            continue
        if fs.tour_distance(xy) < MIN_TOUR_CLEARANCE + 0.1:
            continue
        if occupied and min(math.dist(xy, o) for o in occupied) < 1.0:
            continue
        return [round(float(xy[0]), 3), round(float(xy[1]), 3)], r.id
    raise RuntimeError("could not sample a free placement")


def random_spec(vid: str, seed: int, base_text: str, rooms: list[Room], fs: FreeSpace,
                n_move=2, n_remove=1, n_add=1, n_duplicate=1, n_swap=1) -> dict:
    """Seeded random edit list over the base world. Each model is touched by at most one op."""
    rng = np.random.default_rng(seed)
    models = [m for m in sdf.parse_models(base_text) if m.is_object]
    occupied = [m.xy for m in models]
    hosts = {m.name for m in models if dependents(m, models)}   # never leave something floating
    used: set[str] = set(hosts)

    def pick(prefixes, k):
        pool = sorted(m.name for m in models if model_prefix(m.name) in prefixes and m.name not in used)
        chosen = list(rng.choice(pool, size=min(k, len(pool)), replace=False))
        used.update(chosen)
        return chosen

    by_name = {m.name: m for m in models}
    ops = []
    for name in pick(MOVABLE_PREFIXES, n_move):
        xy, _ = _sample_xy(rng, rooms, fs, [o for o in occupied if o != by_name[name].xy])
        occupied.append(tuple(xy))
        ops.append(dict(op="move", model=name, x=xy[0], y=xy[1], yaw=round(float(rng.uniform(-math.pi, math.pi)), 3)))
    for name in pick(REMOVABLE_PREFIXES, n_remove):
        ops.append(dict(op="remove", model=name))
    for _ in range(n_add):
        uri = ADDABLE[rng.integers(len(ADDABLE))]
        xy, _ = _sample_xy(rng, rooms, fs, occupied)
        occupied.append(tuple(xy))
        ops.append(dict(op="add", uri=uri, x=xy[0], y=xy[1], yaw=round(float(rng.uniform(-math.pi, math.pi)), 3)))
    for name in pick(MOVABLE_PREFIXES, n_duplicate):
        xy, _ = _sample_xy(rng, rooms, fs, occupied)
        occupied.append(tuple(xy))
        ops.append(dict(op="duplicate", model=name, x=xy[0], y=xy[1],
                        yaw=round(float(rng.uniform(-math.pi, math.pi)), 3)))
    for _ in range(n_swap):
        pool = sorted(m.name for m in models if model_prefix(m.name) in SWAPPABLE_PREFIXES and m.name not in used)
        for _ in range(200):
            a, b = rng.choice(pool, size=2, replace=False)
            if by_name[a].label != by_name[b].label and math.dist(by_name[a].xy, by_name[b].xy) > 2.0:
                break
        used.update((a, b))
        ops.append(dict(op="swap", a=str(a), b=str(b)))
    ops = [{k: (str(v) if isinstance(v, np.str_) else v) for k, v in op.items()} for op in ops]
    desc = (f"random: {n_move} move, {n_remove} remove, {n_add} add, {n_duplicate} duplicate, {n_swap} swap")
    return dict(id=vid, description=desc, seed=seed, ops=ops)


# --- build ---------------------------------------------------------------------------------------
def build_variant(spec: dict, out_root=VARIANTS_OUT, base_world=BASE_WORLD, rooms=None, fs=None,
                  plot=True) -> tuple[pathlib.Path, dict, list[str]]:
    rooms = rooms or load_rooms()
    fs = fs or FreeSpace()
    base_text = pathlib.Path(base_world).read_text()
    text, changes = apply_spec(spec, base_text)
    gt = build_ground_truth(spec, text, changes, rooms, base_text)
    warns = check_placements(gt, rooms, fs, base_text)
    gt["warnings"] = warns
    out = pathlib.Path(out_root) / spec["id"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "world.sdf").write_text(text)
    json.dump(gt, open(out / "gt.json", "w"), indent=1)
    dump_spec(spec, out / "spec.yaml")
    if plot:
        plot_variant(gt, fs, out / "preview.png", base_gt=dict(objects=gt_objects(base_text, rooms)))
    return out, gt, warns


def plot_variant(gt: dict, fs: FreeSpace, path, base_gt=None, dsg_objects=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img, res, (ox, oy, _) = fs.img, fs.res, fs.origin
    fig, ax = plt.subplots(figsize=(15, 9))
    ax.imshow(img, cmap="gray", extent=[ox, ox + img.shape[1] * res, oy, oy + img.shape[0] * res], alpha=0.45)
    cmap = plt.get_cmap("Pastel1")
    for i, r in enumerate(gt["rooms"]):
        poly = np.array(r["polygon"] + [r["polygon"][0]])
        ax.fill(poly[:, 0], poly[:, 1], color=cmap(i), alpha=0.35, zorder=0)
        c = np.mean(r["polygon"], axis=0)
        ax.text(c[0], c[1], r["id"], fontsize=13, alpha=0.6, ha="center", weight="bold")
    if fs.tour is not None:
        ax.plot(fs.tour[:, 0], fs.tour[:, 1], "-", color="tab:orange", lw=0.8, alpha=0.6, label="reference tour")
    colors = dict(unchanged="k", moved="tab:blue", swapped="tab:purple", added="tab:green", duplicated="tab:olive")
    for o in gt["objects"]:
        x, y = o["pose"][:2]
        st = o["status"]
        ax.scatter(x, y, s=18 if st == "unchanged" else 60, c=colors[st], zorder=4)
        if st != "unchanged":
            ax.annotate(f"{o['id']} ({o['cls']})", (x, y), fontsize=7, xytext=(4, 4), textcoords="offset points",
                        color=colors[st], weight="bold")
            if "base_pose" in o:
                bx, by = o["base_pose"][:2]
                ax.annotate("", (x, y), (bx, by), arrowprops=dict(arrowstyle="->", color=colors[st], lw=1.2))
        else:
            ax.annotate(o["cls"], (x, y), fontsize=5, xytext=(2, 2), textcoords="offset points", alpha=0.6)
    for o in gt.get("removed", []):
        x, y = o["pose"][:2]
        ax.scatter(x, y, marker="X", s=90, c="tab:red", zorder=5)
        ax.annotate(f"{o['id']} removed", (x, y), fontsize=7, color="tab:red", xytext=(4, -9),
                    textcoords="offset points", weight="bold")
    if dsg_objects is not None:
        for p in dsg_objects:
            ax.scatter(*p[:2], s=45, facecolors="none", edgecolors="tab:cyan", lw=1.2, zorder=3)
        ax.scatter([], [], s=45, facecolors="none", edgecolors="tab:cyan", label="DSG object")
    for st, c in colors.items():
        ax.scatter([], [], c=c, label=st)
    ax.scatter([], [], marker="X", c="tab:red", label="removed")
    ax.set_xlim(-10, 10)
    ax.set_ylim(-6.2, 6.0)
    ax.set_xticks(np.arange(-10, 10.01, 1.0))
    ax.set_yticks(np.arange(-6, 6.01, 1.0))
    ax.tick_params(labelsize=8)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    ax.set_title(f"variant {gt['variant']}: {gt.get('description', '')}")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
