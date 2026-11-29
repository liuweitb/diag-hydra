"""Scene variants of the small house: spec -> world SDF + ground truth.

A variant picks one curated **layout** per room from `scenes/layouts.yaml` and may add its own edit ops:

    id: v003
    description: free text
    layouts: {bedroom: bed_south, living_room: base, gym: mirrored, kitchen: table_north}
    ops:                                          # optional, applied after the layouts
      - {op: move, model: Trash_01_002, x: -3.3, y: 1.0}

A layout is itself a list of ops (same syntax). Ops refer to models by their name in the *current*
world, i.e. after the previous ops:

    move       model: <name> | group: <group>;  x y z yaw (absolute) and/or dx dy dz dyaw (relative).
               For a group the pose is the pose of its first member (the anchor); all members keep their
               pose relative to it. Everything resting on a moved object (TV on its cabinet, tableware on
               the table, ...) is carried along unless `carry: false`.
    remove     model | group; things resting on it are removed too unless `carry: false`
    add        uri (see `diag-scene catalog`), x, y, yaw; optional z (default: the model's usual height), name
    duplicate  model, x, y, yaw; optional name (copies the model, not what rests on it)
    swap       a, b: exchange x, y and yaw (each keeps its own height; carried items follow)
"""
from __future__ import annotations

import dataclasses
import functools
import json
import math
import pathlib
import shutil
import time

import numpy as np
import yaml

from diag.paths import AWS_MODELS, BASE_WORLD, LAYOUTS_YAML, REPO, SIM_PKG, SPECS_DIR, VARIANTS_OUT, labels
from diag.scenes import geometry as G
from diag.scenes import sdf
from diag.scenes.rooms import Room, load_rooms, room_of

WAYPOINTS_YAML = SIM_PKG / "config" / "tour_waypoints.yaml"
STATUS_OF_OP = {"move": "moved", "swap": "swapped", "add": "added", "duplicate": "duplicated", "remove": "removed"}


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


@functools.lru_cache(maxsize=4)
def house_for(base_text: str) -> G.House:
    return G.House(sdf.parse_models(base_text))


# --- layout library ------------------------------------------------------------------------------
@dataclasses.dataclass
class Library:
    groups: dict[str, list[str]]
    layouts: dict[str, dict[str, dict]]     # room function -> layout name -> {regions, description, ops}

    @property
    def functions(self) -> list[str]:
        return list(self.layouts)

    def layout(self, function: str, name: str) -> dict:
        if function not in self.layouts:
            raise SpecError(f"layouts: unknown room function {function!r} "
                            f"(in {LAYOUTS_YAML.name}: {', '.join(self.layouts)})")
        if name not in self.layouts[function]:
            raise SpecError(f"layouts: {function!r} has no layout {name!r} "
                            f"(available: {', '.join(self.layouts[function])})")
        return self.layouts[function][name]

    def touched(self, function: str, name: str) -> set[str]:
        """Models a layout moves, removes or swaps (groups expanded). Two layouts of one variant must not
        touch the same model: each piece of furniture is placed by exactly one room."""
        out = set()
        for op in self.layout(function, name)["ops"]:
            if op.get("op") in ("move", "remove"):
                out |= set(self.groups.get(op["group"], [])) if "group" in op else {op.get("model")}
            elif op.get("op") == "swap":
                out |= {op.get("a"), op.get("b")}
        return out


def load_library(path=LAYOUTS_YAML) -> Library:
    from diag.scenes.rooms import base_functions, function_text

    data = yaml.safe_load(open(path)) if pathlib.Path(path).exists() else {}
    groups = {k: list(v) for k, v in (data.get("groups") or {}).items()}
    regions, known = set(base_functions()), set(function_text())
    layouts = {}
    for function, lays in (data.get("layouts") or {}).items():
        if function not in known:
            raise SpecError(f"{pathlib.Path(path).name}: unknown room function {function!r} "
                            f"(functions are listed in scenes/rooms.yaml)")
        for name, lay in (lays or {}).items():
            lay.setdefault("ops", [])
            lay.setdefault("description", "")
            lay["regions"] = list(lay.get("regions") or [])
            bad = [r for r in lay["regions"] if r not in regions]
            if not lay["regions"] or bad:
                raise SpecError(f"{pathlib.Path(path).name}: layout {function}/{name} needs `regions:` from "
                                f"{sorted(regions)} (got {lay['regions']})")
        layouts[function] = dict(lays or {})
    return Library(groups, layouts)


@dataclasses.dataclass
class Plan:
    layouts: list[tuple[str, str]]          # (function, layout name), in library order
    functions: dict[str, str]               # region -> function
    ops: list[tuple[str, dict]]             # (source, op)


def plan_spec(spec: dict, lib: Library | None = None, require_cover: bool = True) -> Plan:
    """Resolve a spec's layouts into a room plan. Functions the spec doesn't mention keep their `base`
    layout if its regions are still free. Every region must end up with exactly one function."""
    from diag.scenes.rooms import base_functions

    lib = lib or load_library()
    chosen = dict(spec.get("layouts") or {})
    for f, n in chosen.items():
        lib.layout(f, n)
    claim: dict[str, str] = {}
    picked = []
    for f in lib.functions:                                  # explicit choices first
        if f in chosen:
            for r in lib.layout(f, chosen[f])["regions"]:
                if r in claim:
                    raise SpecError(f"layouts: region {r} is used by both {claim[r]} and {f}/{chosen[f]}")
                claim[r] = f"{f}/{chosen[f]}"
            picked.append((f, chosen[f]))
    for f in lib.functions:                                  # then base layouts where there is room
        if f not in chosen and "base" in lib.layouts[f]:
            regs = lib.layouts[f]["base"]["regions"]
            if not any(r in claim for r in regs):
                for r in regs:
                    claim[r] = f"{f}/base"
                picked.append((f, "base"))
    missing = [r for r in base_functions() if r not in claim]
    if missing and require_cover:
        raise SpecError(f"layouts: no room in region(s) {missing}: choose a layout for them "
                        f"(see `diag-scene layouts`)")
    picked.sort(key=lambda fn: lib.functions.index(fn[0]))
    seen: dict[str, str] = {}
    for f, n in picked:
        for m in sorted(lib.touched(f, n)):
            if m in seen:
                raise SpecError(f"layouts: {seen[m]} and {f}/{n} both move {m}")
            seen[m] = f"{f}/{n}"
    ops = [(f"{f}/{n}", op) for f, n in picked for op in lib.layout(f, n)["ops"]]
    ops += [(f"ops[{i}]", op) for i, op in enumerate(spec.get("ops") or [])]
    functions = {r: c.split("/")[0] for r, c in claim.items()}
    return Plan(picked, functions, ops)


def expand_spec(spec: dict, lib: Library | None = None) -> list[tuple[str, dict]]:
    """(source, op) for every op the spec implies: chosen layouts (in library order), then its own ops."""
    return plan_spec(spec, lib).ops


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
    spec["ops"] = spec.get("ops") or []
    spec["layouts"] = spec.get("layouts") or {}
    spec.setdefault("description", "")
    if spec["id"] != p.stem:
        raise ValueError(f"{p}: id {spec['id']!r} must match the file name {p.stem!r}")
    return spec


def dump_spec(spec: dict, path: pathlib.Path) -> None:
    """Write a spec with one flow-style line per op (easy to read and hand-edit)."""
    lines = [f"id: {spec['id']}", f"description: {json.dumps(spec.get('description', ''))}"]
    if spec.get("seed") is not None:
        lines.append(f"seed: {spec['seed']}")
    if spec.get("layouts"):
        lines.append("layouts:")
        lines += [f"  {room}: {name}" for room, name in spec["layouts"].items()]
    lines.append("ops:" if spec.get("ops") else "ops: []")
    for op in spec.get("ops", []):
        items = ", ".join(f"{k}: {_fmt(v)}" for k, v in op.items())
        lines.append(f"  - {{{items}}}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.3f}".rstrip("0").rstrip(".") if v != 0 else "0"
    return str(v)


# --- applying ops --------------------------------------------------------------------------------
class SpecError(ValueError):
    pass


def _find(models, name, where):
    for m in models:
        if m.name == name:
            return m
    raise SpecError(f"{where}: no model named {name!r} in the world at this point "
                    f"(see `diag-scene list-models`; earlier ops may have removed or renamed it)")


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
        pose[5] += float(op["dyaw"])
    pose[5] = sdf.yaw_wrap(pose[5])
    return pose


def rigid(old_anchor, new_anchor):
    """Pose -> pose map that takes old_anchor to new_anchor (planar rotation about the anchor + shifts)."""
    dyaw = new_anchor[5] - old_anchor[5]
    c, s = math.cos(dyaw), math.sin(dyaw)
    dz = new_anchor[2] - old_anchor[2]

    def f(p):
        rx, ry = p[0] - old_anchor[0], p[1] - old_anchor[1]
        return [new_anchor[0] + c * rx - s * ry, new_anchor[1] + s * rx + c * ry, p[2] + dz,
                p[3], p[4], sdf.yaw_wrap(p[5] + dyaw)]
    return f


def _default_z(models, uri):
    zs = [m.pose[2] for m in models if m.uri == uri]
    return zs[0] if zs else 0.0


def support_map(models, house: G.House) -> dict[str, str]:
    """object -> the object it rests on (or sits in, e.g. a lower shelf). A host must be a floor-standing
    or wall-mounted object (not a carpet); the resting object's origin must be inside the host's footprint
    and its lowest point between the host's bottom and 0.3 m above the host's top."""
    objs = [m for m in models if m.is_object or m.cls == "carpet"]
    fps = house.footprints(objs)
    grid = house.grid
    out = {}
    for o in objs:
        fo = fps.get(o.name)
        if fo is None or fo.zmin < 0.05:          # standing on the floor
            continue
        r, c = grid.to_cell(o.xy)
        best = None
        for h in objs:
            fh = fps.get(h.name)
            if h.name == o.name or fh is None or fh.zmax < 0.03 or not fh.mask[r, c]:
                continue
            if fh.zmin + 0.02 <= fo.zmin <= fh.zmax + 0.3 and fh.area > fo.area:
                if best is None or fh.zmax > fps[best].zmax:   # the highest surface below it
                    best = h.name
        if best is not None:
            out[o.name] = best
    return out


def carried(names: list[str], models, house) -> list[str]:
    """Everything resting (transitively) on any of `names`, excluding `names` themselves."""
    sup = support_map(models, house)
    out, frontier = [], set(names)
    while frontier:
        nxt = {o for o, h in sup.items() if h in frontier and o not in names and o not in out}
        out += sorted(nxt)
        frontier = nxt
    return out


def _set_poses(text, models, poses: dict[str, list]) -> str:
    """Set several poses at once (edits from the end of the text so earlier spans stay valid)."""
    by = {m.name: m for m in models}
    for name in sorted(poses, key=lambda n: by[n].span[0], reverse=True):
        text = sdf.set_pose(text, by[name], poses[name])
    return text


def _remove(text, models, names) -> str:
    by = {m.name: m for m in models}
    for name in sorted(names, key=lambda n: by[n].span[0], reverse=True):
        text = sdf.remove_model(text, by[name])
    return text


def _targets(op, lib, models, where) -> list[str]:
    if ("model" in op) == ("group" in op):
        raise SpecError(f"{where}: give exactly one of `model:` or `group:`")
    if "group" in op:
        if op["group"] not in lib.groups:
            raise SpecError(f"{where}: unknown group {op['group']!r} (groups: {', '.join(lib.groups)})")
        names = list(lib.groups[op["group"]])
    else:
        names = [op["model"]]
    for n in names:
        _find(models, n, where)
    return names


def apply_spec(spec: dict, base_text: str, lib: Library | None = None) -> tuple[str, list[dict]]:
    """Apply the spec's layouts and ops in order. Returns (world text, list of change records)."""
    lib = lib or load_library()
    house = house_for(base_text)
    text = base_text
    changes = []
    n_new = 0
    for where, op in plan_spec(spec, lib, require_cover=False).ops:
        models = sdf.parse_models(text)
        by = {m.name: m for m in models}
        kind = op.get("op")
        carry = op.get("carry", True)

        def rec(kind_, name, before, after, **kw):
            changes.append(dict(op=kind_, id=name, before=before, after=after, source=where, **kw))

        if kind == "move":
            names = _targets(op, lib, models, where)
            anchor = by[names[0]]
            f = rigid(anchor.pose, _new_pose(anchor.pose, op))
            extra = carried(names, models, house) if carry else []
            poses = {n: f(by[n].pose) for n in names + extra}
            text = _set_poses(text, models, poses)
            for n in names + extra:
                rec("move", n, by[n].pose, poses[n], **({"via": names[0]} if n in extra else {}))
        elif kind == "remove":
            names = _targets(op, lib, models, where)
            extra = carried(names, models, house) if carry else []
            text = _remove(text, models, names + extra)
            for n in names + extra:
                rec("remove", n, by[n].pose, None, **({"via": names[0]} if n in extra else {}))
        elif kind in ("add", "duplicate"):
            if kind == "add":
                if "uri" not in op:
                    raise SpecError(f"{where}: add needs `uri:` (see `diag-scene catalog`)")
                uri = full_uri(op["uri"])
                if not (AWS_MODELS / uri).exists():
                    raise SpecError(f"{where}: unknown model uri {uri!r} (see `diag-scene catalog`)")
                src = None
                base = [0.0, 0.0, _default_z(models, uri), 0.0, 0.0, 0.0]
            else:
                src = _find(models, op.get("model"), where)
                uri, base = src.uri, list(src.pose)
            n_new += 1
            name = op.get("name") or f"{short_uri(uri)}_{spec['id']}_{n_new}"
            if name in by:
                raise SpecError(f"{where}: model name {name!r} already exists")
            if sdf.label_for_model(name) is None:
                raise SpecError(f"{where}: name {name!r} must start with a known model prefix, e.g. {short_uri(uri)}_...")
            pose = _new_pose(base, op)
            text = sdf.add_model(text, name, uri, pose)
            rec(kind, name, None, pose, **({"from": src.name} if src else {}))
        elif kind == "swap":
            a, b = _find(models, op.get("a"), where), _find(models, op.get("b"), where)
            # exchange x, y, yaw; each keeps its own z (wall height / table height)
            fa = rigid(a.pose, [b.pose[0], b.pose[1], a.pose[2], a.pose[3], a.pose[4], b.pose[5]])
            fb = rigid(b.pose, [a.pose[0], a.pose[1], b.pose[2], b.pose[3], b.pose[4], a.pose[5]])
            ea = carried([a.name], models, house) if carry else []
            eb = carried([b.name], models, house) if carry else []
            poses = {n: fa(by[n].pose) for n in [a.name] + ea} | {n: fb(by[n].pose) for n in [b.name] + eb}
            text = _set_poses(text, models, poses)
            for n in [a.name] + ea + [b.name] + eb:
                other = b.name if n in [a.name] + ea else a.name
                rec("swap", n, by[n].pose, poses[n], other=other)
        else:
            raise SpecError(f"{where}: unknown op {kind!r} (move | remove | add | duplicate | swap)")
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
    """`rooms`: this variant's rooms (region + function). `room` of an object is its room function here;
    `base_room` is the function of the room it stood in in the unmodified house."""
    objs = gt_objects(text, rooms)
    base_objs = {o["id"]: o for o in gt_objects(base_text, load_rooms())}
    status = {}
    for c in changes:
        if status.get(c["id"]) in ("added", "duplicated") and c["op"] != "remove":
            continue                                   # added then moved: still "added"
        status[c["id"]] = STATUS_OF_OP[c["op"]]
    for o in objs:
        st = status.get(o["id"], "unchanged")
        b = base_objs.get(o["id"])
        if st in ("moved", "swapped") and b is not None and np.allclose(b["pose"], o["pose"], atol=1e-4):
            st = "unchanged"                           # moved back to where it was
        o["status"] = st
        if b is not None and st != "unchanged":
            o["base_pose"] = b["pose"]
            o["base_room"] = b["room"]
    ids = {o["id"] for o in objs}
    removed = [dict(base_objs[k], status="removed") for k in base_objs if k not in ids]
    return dict(
        variant=spec["id"], description=spec.get("description", ""), seed=spec.get("seed"),
        layouts=dict(spec.get("layouts") or {}),
        base_world=str(BASE_WORLD.relative_to(REPO)),
        rooms=[dict(id=r.id, name=r.name, region=r.region, polygon=r.polygon.tolist()) for r in rooms],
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


# --- build ---------------------------------------------------------------------------------------
def rig_start(text: str) -> tuple[float, float]:
    i = text.find(sdf.RIG_MARKER)
    m = sdf.POSE_RE.search(text, i) if i >= 0 else None
    if m is None:
        return (5.2, -1.0)
    x, y = (float(v) for v in m.group(1).split()[:2])
    return (x, y)


def tour_waypoints(path=WAYPOINTS_YAML) -> list[tuple[float, float]]:
    return [tuple(w) for w in yaml.safe_load(open(path))["waypoints"]]


@dataclasses.dataclass
class Built:
    text: str
    gt: dict
    issues: list            # list[checks.Issue]
    occupancy: np.ndarray
    tour: G.TourPlan


def evaluate(spec: dict, base_text: str, lib: Library | None = None, require_cover: bool = True) -> Built:
    """Apply the spec and run every check, without writing anything."""
    from diag.scenes import checks

    lib = lib or load_library()
    house = house_for(base_text)
    plan = plan_spec(spec, lib, require_cover=require_cover)
    rooms = load_rooms(plan.functions)
    text, changes = apply_spec(spec, base_text, lib)
    gt = build_ground_truth(spec, text, changes, rooms, base_text)
    gt["room_plan"] = dict(plan.functions)
    gt["layouts_used"] = [f"{f}/{n}" for f, n in plan.layouts]
    models = sdf.parse_models(text)
    occ = house.occupancy(models)
    tour = G.plan_tour(house.grid, occ, rig_start(text), tour_waypoints())
    issues = checks.check_variant(gt, text, base_text, house, rooms, tour)
    return Built(text, gt, issues, occ, tour)


# every plan needs these: the base house's rooms (their furniture has to go somewhere)
PLAN_FUNCTIONS = ("bedroom", "living_room", "kitchen", "gym")


def room_plans(lib: Library | None = None) -> list[dict[str, str]]:
    """Every statically valid choice of layouts: each region used exactly once, the required room
    functions (PLAN_FUNCTIONS) present, no model placed by two layouts. Returned as {function: layout} (base included)."""
    import itertools

    from diag.scenes.rooms import base_functions

    lib = lib or load_library()
    regions = set(base_functions())
    options = [[None] + list(lib.layouts[f]) for f in lib.functions]
    out = []
    for combo in itertools.product(*options):
        pick = {f: n for f, n in zip(lib.functions, combo) if n is not None}
        if any(f not in pick for f in PLAN_FUNCTIONS):
            continue
        regs = [r for f, n in pick.items() for r in lib.layout(f, n)["regions"]]
        if len(regs) != len(set(regs)) or set(regs) != regions:
            continue
        touched = [m for f, n in pick.items() for m in lib.touched(f, n)]
        if len(touched) != len(set(touched)):
            continue
        out.append(pick)
    return out


def compose_spec(vid: str, seed: int, base_text: str, lib: Library | None = None, fixed: dict | None = None,
                 p_base: float = 0.15, tries: int = 50, log=None) -> dict:
    """Seeded random room plan (functions in `fixed` are pinned to that layout); the first plan without
    problems wins. Plans keeping many rooms as they are get weight p_base ** (number of base layouts)."""
    lib = lib or load_library()
    fixed = dict(fixed or {})
    for f, n in fixed.items():
        lib.layout(f, n)
    plans = [p for p in room_plans(lib) if all(p.get(f) == n for f, n in fixed.items())]
    if not plans:
        raise RuntimeError(f"no valid room plan uses {fixed}")
    w = np.array([p_base ** sum(n == "base" for n in p.values()) for p in plans])
    rng = np.random.default_rng(seed)
    order = rng.choice(len(plans), size=len(plans), replace=False, p=w / w.sum())
    for attempt, i in enumerate(order[:tries]):
        chosen = {f: n for f, n in plans[i].items() if n != "base"}
        spec = dict(id=vid, description="composed: " + (", ".join(f"{f}={n}" for f, n in chosen.items()) or "base"),
                    seed=seed, layouts=chosen, ops=[])
        try:
            b = evaluate(spec, base_text, lib)
        except SpecError as e:
            log and log(f"attempt {attempt}: {e}")
            continue
        probs = [i for i in b.issues if i.severity == "problem"]
        if probs:
            log and log(f"attempt {attempt}: rejected {chosen}: {probs[0]}")
            continue
        return spec
    raise RuntimeError(f"no problem-free room plan found in {min(tries, len(plans))} attempts")


def _retire_stale_dsg(out: pathlib.Path, new_text: str) -> str | None:
    """If the variant's world changed since its DSG was built, move the old DSG and summary aside so
    run_variants.sh does not skip it and nothing reads a DSG of a different world."""
    old = out / "world.sdf"
    if not old.exists() or old.read_text() == new_text:
        return None
    leftovers = [p for p in ("hydra", "summary.txt", "summary.json", "dsg.png") if (out / p).exists()]
    if not leftovers:
        return None
    dest = out / "stale" / time.strftime("%Y%m%d-%H%M%S")
    dest.mkdir(parents=True, exist_ok=True)
    for p in leftovers:
        shutil.move(str(out / p), str(dest / p))
    return str(dest.relative_to(out.parent.parent))


def build_variant(spec: dict, out_root=VARIANTS_OUT, base_world=BASE_WORLD, plot=True,
                  lib: Library | None = None) -> tuple[pathlib.Path, dict, list]:
    from diag.scenes import preview

    lib = lib or load_library()
    base_text = pathlib.Path(base_world).read_text()
    b = evaluate(spec, base_text, lib)
    b.gt["issues"] = [i.as_dict() for i in b.issues]
    b.gt["warnings"] = [str(i) for i in b.issues]          # flat strings (older readers)
    out = pathlib.Path(out_root) / spec["id"]
    out.mkdir(parents=True, exist_ok=True)
    stale = _retire_stale_dsg(out, b.text)
    if stale:
        b.gt["retired_dsg"] = stale
    (out / "world.sdf").write_text(b.text)
    json.dump(b.gt, open(out / "gt.json", "w"), indent=1)
    dump_spec(spec, out / "spec.yaml")
    house = house_for(base_text)
    house.write_map(b.occupancy, out / "map")
    np.savetxt(out / "tour.csv", b.tour.path, fmt="%.3f", delimiter=",", header="x,y", comments="")
    if plot:
        preview.plot_variant(b.gt, b.text, base_text, house, b.tour, out / "preview.png")
    return out, b.gt, b.issues
