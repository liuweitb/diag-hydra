"""Ground-truth room polygons (hand-labelled once, shared by all variants)."""
from __future__ import annotations

import dataclasses
import pathlib

import numpy as np
import yaml
from matplotlib.path import Path

from diag.paths import ROOMS_YAML


@dataclasses.dataclass
class Room:
    id: str
    name: str
    polygon: np.ndarray  # (N, 2)

    def contains(self, xy) -> bool:
        return bool(Path(self.polygon).contains_point(tuple(xy[:2])))


def load_rooms(path: str | pathlib.Path = ROOMS_YAML) -> list[Room]:
    data = yaml.safe_load(open(path))
    return [Room(r["id"], r.get("name", r["id"]), np.asarray(r["polygon"], float)) for r in data["rooms"]]


def room_of(xy, rooms: list[Room]) -> str | None:
    for r in rooms:
        if r.contains(xy):
            return r.id
    return None
