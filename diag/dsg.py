"""Hydra DSG (backend/dsg.json) -> a small, editable scene graph for navigation and diagnosis.

Hierarchy kept: building -> rooms -> places -> objects. Two room modes:

* ``hydra``  : Hydra's own room nodes. They carry no names, so each room is named from the objects it
               contains (`name_room`). Merged rooms therefore get a single name: this is how Hydra's
               natural room-segmentation errors reach the navigator.
* ``oracle`` : the hand-labelled ground-truth room polygons (scenes/rooms.yaml); every object is put
               in the polygon that contains it. Used as the clean / oracle room stage.

Only robot-available information is stored on nodes (class, position, bbox, last-seen time, mesh
support). Ground truth is attached separately by `match_to_gt`.
"""
from __future__ import annotations

import collections
import copy
import dataclasses
import json
import math
import pathlib

import numpy as np

from diag.paths import LABEL_NAMES, OBJECT_LABELS
from diag.scenes.rooms import Room, function_text, room_of, scene_rooms, unique_rooms

OBJECTS, PLACES, ROOMS = (2, 0), (3, 0), (4, 0)

# room-type evidence used to name Hydra's unnamed rooms (class -> weight). Deterministic, robot-side.
ROOM_EVIDENCE = {
    "bedroom": {"bed": 3.0, "nightstand": 2.0, "wardrobe": 2.0, "desk": 1.0},
    "living room": {"sofa": 3.0, "tv": 2.0},
    "kitchen": {"appliance": 1.0, "cabinet": 1.0},
    "gym": {"fitness_equipment": 3.0},
    "dining room": {"table": 1.0, "chair": 0.5},
    "office": {"desk": 2.0},
}
ORACLE_ROOM_NAMES = function_text()   # room function id -> name


@dataclasses.dataclass
class ObjectNode:
    id: str                 # short id used in text / by the LLM, e.g. "O12"
    dsg_id: int             # Hydra node id
    label: int
    position: list[float]
    bbox_dims: list[float]
    last_seen_s: float      # last_update_time_ns / 1e9 (sim time)
    support: int            # number of mesh vertices backing the object (proxy for observation count)
    room: str | None = None

    @property
    def cls(self) -> str:
        return LABEL_NAMES.get(self.label, str(self.label))

    @property
    def xy(self):
        return self.position[:2]


@dataclasses.dataclass
class RoomNode:
    id: str                 # "R0", ... (hydra) or polygon id (oracle)
    name: str
    position: list[float]
    n_places: int = 0


@dataclasses.dataclass
class SceneGraph:
    scene: str              # variant the DSG was built in
    room_mode: str
    objects: list[ObjectNode]
    rooms: list[RoomNode]
    end_time_s: float       # last-seen time of the newest node (≈ end of the tour)

    def obj(self, oid: str) -> ObjectNode:
        for o in self.objects:
            if o.id == oid:
                return o
        raise KeyError(oid)

    def room(self, rid: str | None) -> RoomNode | None:
        return next((r for r in self.rooms if r.id == rid), None)

    def room_name(self, rid: str | None) -> str:
        r = self.room(rid)
        return r.name if r else "unknown"

    def copy(self) -> "SceneGraph":
        return copy.deepcopy(self)


def name_room(classes: list[str]) -> str:
    """Room type with the most evidence among the contained object classes (ties: dict order); "room" if
    no type reaches 1.0 (e.g. a lone chair)."""
    counts = collections.Counter(classes)
    scores = {name: sum(w * counts[c] for c, w in ev.items()) for name, ev in ROOM_EVIDENCE.items()}
    best = max(scores.values())
    return next(n for n, s in scores.items() if s == best) if best >= 1.0 else "room"


def load_dsg(path: str | pathlib.Path, scene: str = "", room_mode: str = "hydra",
             rooms: list[Room] | None = None) -> SceneGraph:
    path = pathlib.Path(path)
    if path.is_dir():
        path = path / "backend" / "dsg.json"
    d = json.load(open(path))
    layer = {n["id"]: (n["layer"], n.get("partition", 0)) for n in d["nodes"]}
    nodes = {n["id"]: n for n in d["nodes"]}

    objs = [n for n in d["nodes"] if layer[n["id"]] == OBJECTS and n["attributes"]["semantic_label"] in OBJECT_LABELS]
    objs.sort(key=lambda n: n["id"])
    parent_place, place_room = {}, {}
    for e in d["edges"]:
        for a, b in ((e["source"], e["target"]), (e["target"], e["source"])):
            if layer.get(a) == PLACES and layer.get(b) == OBJECTS:
                parent_place[b] = a
            if layer.get(a) == ROOMS and layer.get(b) == PLACES:
                place_room[b] = a

    out = []
    for i, n in enumerate(objs):
        a = n["attributes"]
        bb = a.get("bounding_box", {})
        out.append(ObjectNode(
            id=f"O{i}", dsg_id=n["id"], label=a["semantic_label"], position=[round(v, 3) for v in a["position"]],
            bbox_dims=[round(v, 3) for v in bb.get("dimensions", [0, 0, 0])],
            last_seen_s=a.get("last_update_time_ns", 0) / 1e9, support=len(a.get("mesh_connections", []))))
    end_time = max([o.last_seen_s for o in out] + [0.0])

    if room_mode == "hydra":
        hydra_rooms = sorted(n["id"] for n in d["nodes"] if layer[n["id"]] == ROOMS)
        rid = {h: f"R{i}" for i, h in enumerate(hydra_rooms)}
        for o, n in zip(out, objs):
            o.room = rid.get(place_room.get(parent_place.get(n["id"])))
        n_places = collections.Counter(place_room.values())
        room_nodes = []
        for h in hydra_rooms:
            classes = [o.cls for o in out if o.room == rid[h]]
            room_nodes.append(RoomNode(rid[h], name_room(classes), [round(v, 3) for v in nodes[h]["attributes"]["position"]],
                                       n_places[h]))
    elif room_mode == "oracle":
        rooms = rooms or scene_rooms(scene)      # the rooms of the scene the graph was built in
        for o in out:
            o.room = room_of(o.xy, rooms)
        room_nodes = [RoomNode(rid, ORACLE_ROOM_NAMES.get(rid, name), [round(float(v), 3) for v in c] + [1.5])
                      for rid, name, c in unique_rooms(rooms)]
    else:
        raise ValueError(f"room_mode must be hydra or oracle, not {room_mode!r}")
    return SceneGraph(scene, room_mode, out, room_nodes, end_time)


def match_to_gt(sg: SceneGraph, gt_objects: list[dict], radius: float = 1.0) -> dict[str, str | None]:
    """GT object id -> matched DSG object id (same label, greedy nearest within `radius`, GT in file
    order). Same rule as summarize_dsg.py."""
    used, out = set(), {}
    for g in gt_objects:
        cands = [(math.dist(o.xy, g["pose"][:2]), o.id) for o in sg.objects
                 if o.label == g["label"] and o.id not in used]
        best = min(cands) if cands else (math.inf, None)
        out[g["id"]] = best[1] if best[0] < radius else None
        if out[g["id"]]:
            used.add(best[1])
    return out


def nearest_objects(sg: SceneGraph, o: ObjectNode, k: int = 3, radius: float = 2.0):
    d = sorted(((math.dist(o.xy, p.xy), p) for p in sg.objects if p.id != o.id), key=lambda x: (x[0], x[1].id))
    return [(p, dist) for dist, p in d[:k] if dist <= radius]


def scene_dsg_path(scene: str) -> pathlib.Path:
    from diag.paths import VARIANTS_OUT
    return VARIANTS_OUT / scene / "hydra" / "backend" / "dsg.json"
