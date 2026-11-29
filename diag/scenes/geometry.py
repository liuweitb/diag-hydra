"""House geometry from the model meshes: object footprints, a walls-only map, tour planning.

The AWS 2D map (`maps/turtlebot3_waffle_pi/map.pgm`) is a lidar scan of the *base* furnished house, so
furniture is baked into it at its original position. Once a variant rearranges a room, that map is
wrong. Instead this module rasterizes the meshes:

* **structure**: walls, doors, windows, curtains of the base world (never edited by variants)
* **footprints**: per object, the xy cells covered by its visual mesh (what the camera sees), with the
  object's z range, so objects at different heights (a lamp over a table) do not collide
* **occupancy**: structure + footprints in a height band, written as a map.pgm/yaml that the tour
  driver plans on (so the camera rig goes around furniture at its *new* position)

All grids share the resolution / origin / shape of the AWS map.
"""
from __future__ import annotations

import dataclasses
import functools
import heapq
import importlib.util
import math
import pathlib
import re
import xml.etree.ElementTree as ET

import numpy as np
import yaml
from PIL import Image, ImageDraw
from scipy import ndimage

from diag.paths import AWS_MODELS, MAP_YAML, SIM_PKG

# mesh loading is shared with hydra_aws_sim/scripts/make_scene_map.py (no ROS imports in it)
_spec = importlib.util.spec_from_file_location("make_scene_map", SIM_PKG / "scripts" / "make_scene_map.py")
_msm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_msm)
rpy_matrix = _msm.rpy_matrix

MODEL_DIRS = (SIM_PKG / "models", AWS_MODELS)     # same lookup order as GZ_SIM_RESOURCE_PATH in the launch
STRUCTURE_PREFIXES = ("HouseWallB", "RoomWall", "Door_", "FoldingDoor", "RoomWindow", "Handle", "Curtain")
NO_FOOTPRINT_PREFIXES = ("FloorB", "RoomCeiling")
TOUR_BAND = (0.05, 1.25)       # m: heights the camera rig (flying at 1 m) must not pass through
TOUR_CLEARANCE = 0.45          # m: tour_driver `clearance` parameter
WALK_CLEARANCE = 0.3           # m: half the width a person needs to walk past furniture


def is_structure(name: str) -> bool:
    return name.startswith(STRUCTURE_PREFIXES)


def model_dir(uri: str) -> pathlib.Path:
    for d in MODEL_DIRS:
        if (d / uri / "model.sdf").exists():
            return d / uri
    raise FileNotFoundError(f"model {uri!r} not found in {[str(d) for d in MODEL_DIRS]}")


@functools.lru_cache(maxsize=None)
def local_tris(uri: str, kind: str = "visual") -> np.ndarray:
    """Triangles (n, 3, 3) of a model's `visual` (or `collision`) meshes in the model frame."""
    d = model_dir(uri)
    root = ET.fromstring(re.sub(r"<!--.*?-->", "", (d / "model.sdf").read_text(), flags=re.S))
    out = []
    for link in root.iter("link"):
        Tl = rpy_matrix(*map(float, (link.findtext("pose") or "0 0 0 0 0 0").split()))
        for el in link.findall(kind):
            Te = rpy_matrix(*map(float, (el.findtext("pose") or "0 0 0 0 0 0").split()))
            mesh = el.find("geometry/mesh")
            if mesh is None:
                t = _primitive_tris(el.find("geometry"))
                if len(t):
                    h = np.concatenate([t, np.ones(t.shape[:2] + (1,))], axis=2)
                    out.append((h @ (Tl @ Te).T)[..., :3])
                continue
            uri_m = mesh.findtext("uri").strip()
            f = d.parent / uri_m.replace("model://", "") if uri_m.startswith("model://") else d / uri_m
            scale = np.array([float(s) for s in (mesh.findtext("scale") or "1 1 1").split()])
            t = _msm.dae_triangles(f) * scale
            h = np.concatenate([t, np.ones(t.shape[:2] + (1,))], axis=2)
            out.append((h @ (Tl @ Te).T)[..., :3])
    if not out and kind == "visual":
        return local_tris(uri, "collision")
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def _prism(ring: np.ndarray, z0: float, z1: float) -> np.ndarray:
    """Closed prism over a convex xy ring (k, 2): side quads + top and bottom fans, as triangles."""
    k = len(ring)
    lo, hi = np.c_[ring, np.full(k, z0)], np.c_[ring, np.full(k, z1)]
    tris = []
    for i in range(k):
        j = (i + 1) % k
        tris += [[lo[i], lo[j], hi[j]], [lo[i], hi[j], hi[i]]]
    for i in range(1, k - 1):
        tris += [[lo[0], lo[i], lo[i + 1]], [hi[0], hi[i], hi[i + 1]]]
    return np.array(tris)


def _primitive_tris(geom) -> np.ndarray:
    """Box / cylinder / sphere SDF geometry as a coarse prism (enough for footprints)."""
    if geom is None:
        return np.zeros((0, 3, 3))
    if geom.find("box") is not None:
        sx, sy, sz = (float(v) for v in geom.findtext("box/size").split())
        ring = np.array([[-sx, -sy], [sx, -sy], [sx, sy], [-sx, sy]]) / 2
        return _prism(ring, -sz / 2, sz / 2)
    for kind in ("cylinder", "sphere"):
        if geom.find(kind) is not None:
            r = float(geom.findtext(f"{kind}/radius"))
            half = float(geom.findtext("cylinder/length")) / 2 if kind == "cylinder" else r
            a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
            return _prism(np.c_[r * np.cos(a), r * np.sin(a)], -half, half)
    return np.zeros((0, 3, 3))


def world_tris(uri: str, pose) -> np.ndarray:
    t = local_tris(uri)
    h = np.concatenate([t, np.ones(t.shape[:2] + (1,))], axis=2)
    return (h @ rpy_matrix(*pose).T)[..., :3]


@dataclasses.dataclass
class Grid:
    res: float
    origin: tuple[float, float]
    shape: tuple[int, int]          # (rows, cols); row 0 is the *top* (max y), as in the pgm

    @classmethod
    def from_map(cls, map_yaml=MAP_YAML) -> "Grid":
        info = yaml.safe_load(open(map_yaml))
        img = Image.open(pathlib.Path(map_yaml).parent / info["image"])
        return cls(info["resolution"], tuple(info["origin"][:2]), (img.height, img.width))

    def to_px(self, xy) -> np.ndarray:
        """World xy (..., 2) -> continuous pixel coords (col, row) for PIL drawing."""
        xy = np.asarray(xy, float)
        return np.stack([(xy[..., 0] - self.origin[0]) / self.res,
                         self.shape[0] - (xy[..., 1] - self.origin[1]) / self.res], axis=-1)

    def to_cell(self, xy) -> tuple[int, int]:
        c = int((xy[0] - self.origin[0]) / self.res)
        r = self.shape[0] - 1 - int((xy[1] - self.origin[1]) / self.res)
        return min(max(r, 0), self.shape[0] - 1), min(max(c, 0), self.shape[1] - 1)

    def to_world(self, cell) -> tuple[float, float]:
        r, c = cell
        return ((c + 0.5) * self.res + self.origin[0], (self.shape[0] - 1 - r + 0.5) * self.res + self.origin[1])

    @property
    def extent(self):
        return [self.origin[0], self.origin[0] + self.shape[1] * self.res,
                self.origin[1], self.origin[1] + self.shape[0] * self.res]

    def raster(self, tris_xy: np.ndarray) -> np.ndarray:
        """Boolean mask of the cells covered by 2D triangles (n, 3, 2). Degenerate (edge-on) triangles,
        e.g. vertical wall faces, are drawn as lines."""
        img = Image.new("1", (self.shape[1], self.shape[0]), 0)
        d = ImageDraw.Draw(img)
        for tri in self.to_px(tris_xy):
            d.polygon([tuple(p) for p in tri], fill=1, outline=1)
        return np.array(img, bool)


@dataclasses.dataclass
class Footprint:
    name: str
    mask: np.ndarray        # bool grid
    zmin: float
    zmax: float

    @property
    def area(self) -> float:
        return float(self.mask.sum())


def footprint(grid: Grid, name: str, uri: str, pose, band=(0.02, 2.2), fill=True) -> Footprint | None:
    """Cells covered by the model's mesh between band[0] and band[1] (world z), holes filled (hollow
    meshes such as the wardrobe are drawn as outlines otherwise). None if nothing is in the band."""
    w = world_tris(uri, pose)
    if not len(w):
        return None
    z0, z1 = w[..., 2].min(1), w[..., 2].max(1)
    keep = w[(z1 > band[0]) & (z0 < band[1])]
    if not len(keep):
        return None
    mask = grid.raster(keep[..., :2])
    if fill:
        mask = ndimage.binary_fill_holes(mask)
    return Footprint(name, mask, float(keep[..., 2].min()), float(keep[..., 2].max()))


class House:
    """Walls-only map of the base world + helpers to evaluate a furnished world on it."""

    def __init__(self, base_models, map_yaml=MAP_YAML):
        self.grid = Grid.from_map(map_yaml)
        st = np.zeros(self.grid.shape, bool)
        for m in base_models:
            if is_structure(m.name):
                fp = footprint(self.grid, m.name, m.uri, m.pose, band=TOUR_BAND, fill=False)
                if fp is not None:
                    st |= fp.mask
        self.structure = st
        # outside the house = free cells connected to the grid border
        lab, _ = ndimage.label(~st)
        border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        self.outside = np.isin(lab, border[border > 0])
        self.wall_dist = ndimage.distance_transform_edt(~st) * self.grid.res     # m to the nearest wall cell
        self._fp_cache: dict = {}

    def footprints(self, models) -> dict[str, Footprint]:
        out = {}
        for m in models:
            if is_structure(m.name) or m.name.startswith(NO_FOOTPRINT_PREFIXES):
                continue
            key = (m.uri, tuple(round(v, 6) for v in m.pose))
            if key not in self._fp_cache:
                self._fp_cache[key] = footprint(self.grid, m.name, m.uri, m.pose)
            fp = self._fp_cache[key]
            if fp is not None:
                out[m.name] = dataclasses.replace(fp, name=m.name)
        return out

    def occupancy(self, models, band=TOUR_BAND) -> np.ndarray:
        """Structure + every object whose mesh reaches into the height band (band-limited footprint)."""
        occ = self.structure | self.outside
        for m in models:
            if is_structure(m.name) or m.name.startswith(NO_FOOTPRINT_PREFIXES):
                continue
            fp = footprint(self.grid, m.name, m.uri, m.pose, band=band)
            if fp is not None:
                occ |= fp.mask
        return occ

    def write_map(self, occ: np.ndarray, prefix: pathlib.Path) -> pathlib.Path:
        """Occupancy -> <prefix>.pgm/.yaml in the format of the AWS map (0 = occupied, 254 = free)."""
        prefix = pathlib.Path(prefix)
        Image.fromarray(np.where(occ, 0, 254).astype(np.uint8), "L").save(prefix.with_suffix(".pgm"))
        info = dict(image=prefix.with_suffix(".pgm").name, resolution=self.grid.res,
                    origin=[self.grid.origin[0], self.grid.origin[1], 0.0], negate=0,
                    occupied_thresh=0.65, free_thresh=0.196)
        prefix.with_suffix(".yaml").write_text(yaml.safe_dump(info, default_flow_style=None))
        return prefix.with_suffix(".yaml")


# --- tour planning (mirrors hydra_aws_sim/tour_driver.py, which can't be imported without ROS) -----
def _astar(dist, start, goal, clearance):
    h, w = dist.shape
    passable = dist >= clearance
    cost_extra = np.clip(1.0 - dist / (2.0 * clearance), 0.0, 1.0) * 4.0
    nbrs = [(-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1),
            (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
    openq = [(0.0, start)]
    g = {start: 0.0}
    parent = {}
    while openq:
        _, cur = heapq.heappop(openq)
        if cur == goal:
            path = [cur]
            while cur in parent:
                cur = parent[cur]
                path.append(cur)
            return path[::-1]
        for dr, dc, c in nbrs:
            nr, nc = cur[0] + dr, cur[1] + dc
            if not (0 <= nr < h and 0 <= nc < w) or not passable[nr, nc]:
                continue
            ng = g[cur] + c * (1.0 + cost_extra[nr, nc])
            if ng < g.get((nr, nc), math.inf):
                g[(nr, nc)] = ng
                parent[(nr, nc)] = cur
                heapq.heappush(openq, (ng + math.hypot(goal[0] - nr, goal[1] - nc), (nr, nc)))
    return None


@dataclasses.dataclass
class TourPlan:
    path: np.ndarray                    # (n, 2) world xy
    snapped: list[tuple[tuple, float]]  # per waypoint: (snapped xy, snap distance m)
    failed: list[tuple]                 # (a, b) segments without a path


def plan_tour(grid: Grid, occ: np.ndarray, start, waypoints, clearance=TOUR_CLEARANCE) -> TourPlan:
    dist = ndimage.distance_transform_edt(~occ) * grid.res
    lab, n = ndimage.label(dist >= clearance)
    main = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1) if n else np.zeros_like(occ)
    rr, cc = np.where(main)

    def snap(xy):
        cell = grid.to_cell(xy)
        if main[cell]:
            return cell
        i = np.argmin((rr - cell[0]) ** 2 + (cc - cell[1]) ** 2)
        return int(rr[i]), int(cc[i])

    pts = [tuple(start)] + [tuple(w) for w in waypoints]
    cells = [snap(p) for p in pts]
    snapped = [(grid.to_world(c), math.dist(p, grid.to_world(c))) for p, c in zip(pts[1:], cells[1:])]
    path, failed = [], []
    for (a, b), (ca, cb) in zip(zip(pts[:-1], pts[1:]), zip(cells[:-1], cells[1:])):
        seg = _astar(dist, ca, cb, clearance)
        if seg is None:
            failed.append((a, b))
            continue
        path += [grid.to_world(c) for c in seg[::4]] + [grid.to_world(seg[-1])]
    return TourPlan(np.array(path).reshape(-1, 2), snapped, failed)


def segment_distance(xy, path: np.ndarray) -> float:
    """Distance from a point to a polyline."""
    if len(path) < 2:
        return math.inf
    p, a, b = np.asarray(xy[:2], float), path[:-1], path[1:]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
    return float(np.min(np.linalg.norm(a + t[:, None] * ab - p, axis=1)))
