#!/usr/bin/env python3
"""2D occupancy map of a world for a full-size robot: the base map plus the footprint of every collision
triangle between z_lo and z_hi (table tops, sofa backs, ... that a 2D lidar map misses), at the object
poses of *this* world (scene variants move objects).

Usage: make_scene_map.py <world.sdf> <base map.yaml> <models dir> <out prefix> [z_lo] [z_hi]
Writes <out prefix>.pgm/.yaml (same resolution and origin as the base map).
"""
import math
import pathlib
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
import yaml
from PIL import Image, ImageDraw


def strip_ns(root):
    for e in root.iter():
        if "}" in e.tag:
            e.tag = e.tag.split("}", 1)[1]
    return root


def rpy_matrix(x, y, z, r, p, w):
    cr, sr, cp, sp, cw, sw = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(w), math.sin(w)
    T = np.eye(4)
    T[:3, :3] = [[cw * cp, cw * sp * sr - sw * cr, cw * sp * cr + sw * sr],
                 [sw * cp, sw * sp * sr + cw * cr, sw * sp * cr - cw * sr],
                 [-sp, cp * sr, cp * cr]]
    T[:3, 3] = [x, y, z]
    return T


def node_transform(node):
    T = np.eye(4)
    for c in node:
        v = [float(t) for t in (c.text or "").split()]
        if c.tag == "matrix":
            T = T @ np.array(v).reshape(4, 4)
        elif c.tag == "translate":
            M = np.eye(4); M[:3, 3] = v; T = T @ M
        elif c.tag == "scale":
            T = T @ np.diag(v + [1])
        elif c.tag == "rotate":
            ax, ang = np.array(v[:3]), math.radians(v[3])
            ax = ax / (np.linalg.norm(ax) or 1)
            K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
            M = np.eye(4); M[:3, :3] = np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K
            T = T @ M
    return T


def dae_triangles(path):
    """All triangles of a COLLADA file in metres, Z up: array (n, 3, 3)."""
    root = strip_ns(ET.parse(path).getroot())
    unit = root.find("asset/unit")
    scale = float(unit.get("meter")) if unit is not None else 1.0
    up = (root.findtext("asset/up_axis") or "Z_UP").strip()
    floats = {s.get("id"): np.array(s.findtext("float_array").split(), float)
              for s in root.iter("source") if s.find("float_array") is not None}
    geoms = {}
    for g in root.iter("geometry"):
        mesh = g.find("mesh")
        if mesh is None:
            continue
        verts = {v.get("id"): v.find("input[@semantic='POSITION']").get("source")[1:] for v in mesh.iter("vertices")}
        tris = []
        for prim in list(mesh.iter("triangles")) + list(mesh.iter("polylist")) + list(mesh.iter("polygons")):
            inputs = prim.findall("input")
            stride = max(int(i.get("offset", 0)) for i in inputs) + 1
            vin = next(i for i in inputs if i.get("semantic") == "VERTEX")
            pos = floats[verts[vin.get("source")[1:]]].reshape(-1, 3)
            off = int(vin.get("offset", 0))
            plist = prim.findall("p")
            parts = [np.array(p.text.split(), int) for p in plist if p.text and p.text.strip()]
            idx = np.concatenate(parts) if parts else np.zeros(0, int)
            vidx = idx[off::stride]
            if prim.tag == "triangles":
                counts = [3] * (len(vidx) // 3)
            elif prim.tag == "polylist":
                counts = [int(c) for c in prim.findtext("vcount").split()]
            else:
                counts = [len(np.array(p.text.split(), int)[off::stride]) for p in plist if p.text]
            k = 0
            for n in counts:
                poly = vidx[k:k + n]
                for j in range(1, n - 1):
                    tris.append(pos[[poly[0], poly[j], poly[j + 1]]])
                k += n
        geoms[g.get("id")] = np.array(tris).reshape(-1, 3, 3)

    out = []

    def walk(node, T):
        T = T @ node_transform(node)
        for ig in node.findall("instance_geometry"):
            t = geoms.get(ig.get("url")[1:])
            if t is not None and len(t):
                h = np.concatenate([t, np.ones(t.shape[:2] + (1,))], axis=2)
                out.append((h @ T.T)[..., :3])
        for ch in node.findall("node"):
            walk(ch, T)

    for vs in root.iter("visual_scene"):
        for n in vs.findall("node"):
            walk(n, np.eye(4))
    tris = np.concatenate(out) if out else np.zeros((0, 3, 3))
    tris = tris * scale
    if up == "Y_UP":
        tris = tris[..., [0, 2, 1]] * np.array([1, -1, 1])
    return tris


def model_collision_tris(model_dir, cache={}):
    """Collision triangles of a model in its own frame (mesh scale and collision/link poses applied)."""
    if model_dir in cache:
        return cache[model_dir]
    text = re.sub(r"<!--.*?-->", "", (model_dir / "model.sdf").read_text(), flags=re.S)
    root = ET.fromstring(text)
    tris = []
    for link in root.iter("link"):
        Tl = rpy_matrix(*map(float, link.findtext("pose", "0 0 0 0 0 0").split()))
        for col in link.findall("collision"):
            Tc = rpy_matrix(*map(float, col.findtext("pose", "0 0 0 0 0 0").split()))
            mesh = col.find("geometry/mesh")
            if mesh is None:
                continue
            uri = mesh.findtext("uri").strip()
            f = model_dir.parent / uri.replace("model://", "") if uri.startswith("model://") else model_dir / uri
            t = dae_triangles(f) * np.array([float(s) for s in mesh.findtext("scale", "1 1 1").split()])
            h = np.concatenate([t, np.ones(t.shape[:2] + (1,))], axis=2)
            tris.append((h @ (Tl @ Tc).T)[..., :3])
    cache[model_dir] = np.concatenate(tris) if tris else np.zeros((0, 3, 3))
    return cache[model_dir]


def world_models(world):
    text = re.sub(r"<!--.*?-->", "", pathlib.Path(world).read_text(), flags=re.S)
    for m in re.finditer(r"<model name='([^']+)'>(.*?)</model>", text, flags=re.S):
        uri = re.search(r"<uri>model://([^<]+)</uri>", m.group(2))
        pose = re.findall(r"<pose[^>]*>([^<]+)</pose>", m.group(2).split("</include>")[-1])
        if uri:
            yield m.group(1), uri.group(1).strip(), [float(v) for v in (pose[-1].split() if pose else [0] * 6)]


def main():
    world, base_yaml, models, out = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), sys.argv[4]
    z_lo = float(sys.argv[5]) if len(sys.argv) > 5 else 0.05
    z_hi = float(sys.argv[6]) if len(sys.argv) > 6 else 1.4
    info = yaml.safe_load(open(base_yaml))
    img = Image.open(base_yaml.parent / info["image"]).convert("L")
    res, (ox, oy) = info["resolution"], info["origin"][:2]
    H = img.height
    draw = ImageDraw.Draw(img)
    n_models = n_tris = 0
    for name, uri, pose in world_models(world):
        if not (models / uri / "model.sdf").exists():
            continue
        t = model_collision_tris(models / uri)
        if not len(t):
            continue
        h = np.concatenate([t, np.ones(t.shape[:2] + (1,))], axis=2)
        w = (h @ rpy_matrix(*pose).T)[..., :3]
        zmin, zmax = w[..., 2].min(1), w[..., 2].max(1)
        keep = w[(zmax > z_lo) & (zmin < z_hi)]
        # skip floors / carpets / walls already in the map? walls are kept (harmless); floors are below z_lo
        for tri in keep:
            px = [((x - ox) / res, H - 1 - (y - oy) / res) for x, y, _ in tri]
            draw.polygon(px, fill=0)
        n_models += 1
        n_tris += len(keep)
    out = pathlib.Path(out)
    img.save(out.with_suffix(".pgm"))
    info["image"] = out.with_suffix(".pgm").name
    out.with_suffix(".yaml").write_text(yaml.safe_dump(info))
    print(f"[make_scene_map] {n_models} models, {n_tris} triangles in [{z_lo}, {z_hi}] m -> {out.with_suffix('.yaml')}")


if __name__ == "__main__":
    main()
