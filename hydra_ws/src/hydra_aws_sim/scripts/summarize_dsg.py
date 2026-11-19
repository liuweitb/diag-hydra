#!/usr/bin/env python3
"""Summarize a Hydra scene graph from the AWS small house run (no spark_dsg needed).

- node counts per layer
- objects per semantic label, matched against ground-truth model poses in the world
- top-down plot: occupancy map, trajectory, places, objects (detected vs GT), rooms

Usage: summarize_dsg.py <hydra output dir> <world.sdf> <map.yaml> [--plot out.png]
"""
import argparse
import collections
import csv
import json
import pathlib
import re
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hydra_aws_sim.labels import LABELS, label_for_model  # noqa: E402

NAMES = {i: n for i, n, _, _ in LABELS}
OBJECT_LABELS = {i for i, _, o, _ in LABELS if o}
LAYERS = {(2, 0): "objects", (2, 97): "agents", (3, 0): "places", (3, 1): "mesh_places",
          (4, 0): "rooms", (5, 0): "buildings"}


def gt_objects(world):
    """(name, label, xy) for every object-class model in the generated world."""
    text = pathlib.Path(world).read_text()
    out = []
    for name, block in re.findall(r"<model name='([^']+)'>(.*?)</model>", text, flags=re.S):
        label = label_for_model(name)
        pose = re.search(r"<pose[^>]*>([^<]+)</pose>\s*$", block.strip())
        if label in OBJECT_LABELS and pose:
            xyz = [float(v) for v in pose.group(1).split()[:3]]
            out.append((name, label, np.array(xyz[:2])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output_dir")
    ap.add_argument("world")
    ap.add_argument("map_yaml")
    ap.add_argument("--plot", default=None)
    ap.add_argument("--match_radius", type=float, default=1.0)
    args = ap.parse_args()

    out = pathlib.Path(args.output_dir)
    dsg = json.load(open(out / "backend" / "dsg.json"))
    nodes = dsg["nodes"]
    by_layer = collections.defaultdict(list)
    for n in nodes:
        by_layer[LAYERS.get((n["layer"], n.get("partition", 0)), str(n["layer"]))].append(n)

    print("== node counts")
    for k in ["buildings", "rooms", "places", "mesh_places", "objects", "agents"]:
        print(f"  {k:12s} {len(by_layer[k])}")
    print(f"  edges        {len(dsg['edges'])}")

    objs = by_layer["objects"]
    det = [(o["attributes"]["semantic_label"], np.array(o["attributes"]["position"][:2])) for o in objs]
    gts = gt_objects(args.world)

    # greedy per-label matching (GT model origin vs detected centroid; origins are approximate)
    print(f"\n== objects by label (detected vs GT models, match radius {args.match_radius} m)")
    print(f"  {'label':18s} {'det':>4s} {'gt':>4s} {'matched_gt':>10s}")
    tot_det = tot_gt = tot_match = 0
    matched_det = set()
    for lbl in sorted(OBJECT_LABELS):
        d = [(i, p) for i, (l, p) in enumerate(det) if l == lbl]
        g = [p for _, l, p in gts if l == lbl]
        m = 0
        used = set()
        for gp in g:
            cands = [(np.linalg.norm(p - gp), i) for i, p in d if i not in used]
            if cands and min(cands)[0] < args.match_radius:
                used.add(min(cands)[1])
                m += 1
        matched_det |= used
        tot_det, tot_gt, tot_match = tot_det + len(d), tot_gt + len(g), tot_match + m
        if d or g:
            print(f"  {NAMES[lbl]:18s} {len(d):4d} {len(g):4d} {m:10d}")
    print(f"  {'TOTAL':18s} {tot_det:4d} {tot_gt:4d} {tot_match:10d}"
          f"   (GT recall {tot_match / max(tot_gt, 1):.0%}, det precision {len(matched_det) / max(tot_det, 1):.0%})")

    print("\n== rooms")
    for r in by_layer["rooms"]:
        a = r["attributes"]
        print(f"  {a.get('name', r['id'])}: position {np.round(a['position'], 2).tolist()}")

    if not args.plot:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    info = yaml.safe_load(open(args.map_yaml))
    img = np.array(Image.open(pathlib.Path(args.map_yaml).parent / info["image"]))
    res, (ox, oy, _) = info["resolution"], info["origin"]
    extent = [ox, ox + img.shape[1] * res, oy, oy + img.shape[0] * res]

    fig, ax = plt.subplots(figsize=(14, 9))
    ax.imshow(img, cmap="gray", extent=extent, alpha=0.5)
    traj = np.array([[float(r["x"]), float(r["y"])] for r in csv.DictReader(open(out / "backend" / "trajectory.csv"))])
    ax.plot(traj[:, 0], traj[:, 1], "-", color="tab:orange", lw=1, label="trajectory (agent nodes)")

    places = np.array([p["attributes"]["position"][:2] for p in by_layer["places"]])
    if len(places):
        ax.scatter(places[:, 0], places[:, 1], s=6, c="tab:green", alpha=0.5, label="places (GVD)")

    rooms = by_layer["rooms"]
    room_of_place = {}
    node_room = {r["id"]: i for i, r in enumerate(rooms)}
    for e in dsg["edges"]:
        for a, b in ((e["source"], e["target"]), (e["target"], e["source"])):
            if a in node_room:
                room_of_place[b] = node_room[a]
    cmap = plt.get_cmap("tab10")
    for p in by_layer["places"]:
        if p["id"] in room_of_place:
            xy = p["attributes"]["position"][:2]
            ax.scatter(*xy, s=40, facecolors="none", edgecolors=[cmap(room_of_place[p["id"]] % 10)], lw=1.2)
    for i, r in enumerate(rooms):
        xy = r["attributes"]["position"][:2]
        ax.scatter(*xy, s=250, marker="*", c=[cmap(i % 10)], edgecolors="k", zorder=5)
        ax.annotate(f"room {i}", xy, fontsize=9, weight="bold", xytext=(5, 5), textcoords="offset points")

    for _, lbl, p in gts:
        ax.scatter(*p, marker="x", c="k", s=25)
    for i, (lbl, p) in enumerate(det):
        ax.scatter(*p, s=30, c="tab:blue" if i in matched_det else "tab:red", zorder=4)
        ax.annotate(NAMES.get(lbl, str(lbl)), p, fontsize=6, xytext=(2, 2), textcoords="offset points")
    ax.scatter([], [], marker="x", c="k", label="GT object model origin")
    ax.scatter([], [], c="tab:blue", label="object (matched)")
    ax.scatter([], [], c="tab:red", label="object (unmatched)")
    ax.scatter([], [], marker="*", s=150, c="gray", edgecolors="k", label="room (places ring = membership)")
    ys, xs = np.where(img != 205)
    ax.set_xlim(ox + (xs.min() - 10) * res, ox + (xs.max() + 10) * res)
    ax.set_ylim(oy + (img.shape[0] - ys.max() - 10) * res, oy + (img.shape[0] - ys.min() + 10) * res)
    ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=8, bbox_to_anchor=(1.0, 1.0))
    ax.set_title("Hydra scene graph — AWS small house (Gazebo Sim, GT semantics)")
    fig.tight_layout()
    fig.savefig(args.plot, dpi=110)
    print(f"\nwrote {args.plot}")


if __name__ == "__main__":
    main()
