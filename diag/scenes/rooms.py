"""Ground-truth rooms: fixed geometric regions (scenes/rooms.yaml) + a function per region per variant.

A `Room` is one region with the function it has in a given scene. Its `id` is the function
(`bedroom`, `dining_room`, ...), so two regions with the same function form one room (in the base house
the bedroom is the whole west wing, i.e. both west regions). Task text and the oracle scene graph name
rooms by function, so they follow a room when a variant moves it to another part of the house.
"""
from __future__ import annotations

import dataclasses
import functools
import json
import pathlib

import numpy as np
import yaml
from matplotlib.path import Path

from diag.paths import ROOMS_YAML, VARIANTS_OUT


@dataclasses.dataclass
class Room:
    id: str                  # function, e.g. "bedroom"
    name: str                # how instructions name it, e.g. "dining room"
    polygon: np.ndarray      # (N, 2)
    region: str = ""         # fixed geometric region, e.g. "west_north"

    def contains(self, xy) -> bool:
        return bool(Path(self.polygon).contains_point(tuple(xy[:2])))


@functools.lru_cache(maxsize=4)
def _data(path: str) -> dict:
    return yaml.safe_load(open(path))


def function_text(path=ROOMS_YAML) -> dict[str, str]:
    """function id -> how instructions name it."""
    return dict(_data(str(path))["functions"])


def base_functions(path=ROOMS_YAML) -> dict[str, str]:
    """region -> function in the unmodified house."""
    return {r["id"]: r["function"] for r in _data(str(path))["regions"]}


def load_rooms(functions: dict[str, str] | None = None, path=ROOMS_YAML) -> list[Room]:
    """One Room per region, with the given region -> function map (default: the unmodified house)."""
    data = _data(str(path))
    fn = base_functions(path) | dict(functions or {})
    text = function_text(path)
    return [Room(fn[r["id"]], text.get(fn[r["id"]], fn[r["id"]]), np.asarray(r["polygon"], float), r["id"])
            for r in data["regions"]]


def rooms_from_gt(gt: dict) -> list[Room]:
    return [Room(r["id"], r.get("name", r["id"]), np.asarray(r["polygon"], float), r.get("region", ""))
            for r in gt["rooms"]]


def scene_rooms(scene: str | None) -> list[Room]:
    """The rooms of a built scene variant (from its gt.json); the unmodified house if unknown."""
    p = VARIANTS_OUT / scene / "gt.json" if scene else None
    if p is not None and p.exists():
        return rooms_from_gt(json.load(open(p)))
    return load_rooms()


def room_of(xy, rooms: list[Room]) -> str | None:
    for r in rooms:
        if r.contains(xy):
            return r.id
    return None


def unique_rooms(rooms: list[Room]) -> list[tuple[str, str, np.ndarray]]:
    """(function id, name, centroid) once per function; the centroid is the area-weighted mean over
    its regions (rectangles)."""
    out: dict[str, list] = {}
    for r in rooms:
        lo, hi = r.polygon.min(0), r.polygon.max(0)
        area = float(np.prod(hi - lo))
        out.setdefault(r.id, [r.name, 0.0, np.zeros(2)])
        out[r.id][1] += area
        out[r.id][2] = out[r.id][2] + area * r.polygon.mean(0)
    return [(rid, name, c / a) for rid, (name, a, c) in out.items()]
