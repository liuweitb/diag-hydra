#!/usr/bin/env python3
"""Summarize a Hydra scene graph from the AWS small house run (no spark_dsg needed).

- node counts per layer
- objects per semantic label, matched against ground-truth model poses in the world
- top-down plot: occupancy map, trajectory, places, objects (detected vs GT), rooms

Usage: summarize_dsg.py <hydra output dir> <world.sdf> <map.yaml> [--plot out.png]
                        [--gt gt.json] [--json metrics.json]

Works on the base world and on any scene variant. Ground truth comes from the world SDF
(models inside <!-- --> comments are not simulated and are ignored), or from a variant's
gt.json (`diag-scene build`), which also provides hand-labelled room polygons: each Hydra room
is then reported with the ground-truth rooms its places fall in.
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
    """(name, label, xy) for every active object-class model in the world SDF."""
    text = re.sub(r"<!--.*?-->", "", pathlib.Path(world).read_text(), flags=re.S)  # commented = not simulated
    out = []
    for name, block in re.findall(r"<model name='([^']+)'>(.*?)</model>", text, flags=re.S):
        label = label_for_model(name)
        tail = block[block.find("</include>"):] if "</include>" in block else block
        pose = re.search(r"<pose[^>]*>([^<]+)</pose>", tail)   # the model's own pose (not always last)
        if label in OBJECT_LABELS and pose:
            xyz = [float(v) for v in pose.group(1).split()[:3]]
            out.append((name, label, np.array(xyz[:2])))
    return out


def gt_from_json(path):
    gt = json.load(open(path))
    objs = [(o["id"], o["label"], np.array(o["pose"][:2])) for o in gt["objects"]]
    return objs, gt.get("rooms", [])


def in_polygon(xy, poly):
    """Even-odd ray casting."""
    x, y = xy
    inside = False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def true_room(xy, rooms):
    for r in rooms:
        if in_polygon(xy, r["polygon"]):
            return r["id"]
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output_dir")
    ap.add_argument("world")
    ap.add_argument("map_yaml")
    ap.add_argument("--plot", default=None)
    ap.add_argument("--match_radius", type=float, default=1.0)
    ap.add_argument("--gt", default=None, help="variant gt.json (objects + room polygons) instead of parsing the SDF")
    ap.add_argument("--json", default=None, help="write the metrics here")
    args = ap.parse_args()
    metrics = {}

    out = pathlib.Path(args.output_dir)
    dsg = json.load(open(out / "backend" / "dsg.json"))
    nodes = dsg["nodes"]
    by_layer = collections.defaultdict(list)
    for n in nodes:
        by_layer[LAYERS.get((n["layer"], n.get("partition", 0)), str(n["layer"]))].append(n)

    print("== node counts")
    metrics["counts"] = {k: len(by_layer[k]) for k in ["buildings", "rooms", "places", "mesh_places", "objects", "agents"]}
    metrics["counts"]["edges"] = len(dsg["edges"])
    for k, v in metrics["counts"].items():
        print(f"  {k:12s} {v}")

    objs = by_layer["objects"]
    det = [(o["attributes"]["semantic_label"], np.array(o["attributes"]["position"][:2])) for o in objs]
    if args.gt:
        gts, gt_rooms = gt_from_json(args.gt)
    else:
        gts, gt_rooms = gt_objects(args.world), []

    # greedy per-label matching (GT model origin vs detected centroid; origins are approximate)
    print(f"\n== objects by label (detected vs GT models, match radius {args.match_radius} m)")
    print(f"  {'label':18s} {'det':>4s} {'gt':>4s} {'matched_gt':>10s}")
    tot_det = tot_gt = tot_match = 0
    matched_det = set()
    gt_match = {}   # GT name -> matched DSG node id (or None)
    metrics["per_label"] = {}
    for lbl in sorted(OBJECT_LABELS):
        d = [(i, p) for i, (l, p) in enumerate(det) if l == lbl]
        g = [(name, p) for name, l, p in gts if l == lbl]
        m = 0
        used = set()
        for name, gp in g:
            cands = [(np.linalg.norm(p - gp), i) for i, p in d if i not in used]
            gt_match[name] = None
            if cands and min(cands)[0] < args.match_radius:
                used.add(min(cands)[1])
                gt_match[name] = objs[min(cands)[1]]["id"]
                m += 1
        matched_det |= used
        tot_det, tot_gt, tot_match = tot_det + len(d), tot_gt + len(g), tot_match + m
        if d or g:
            print(f"  {NAMES[lbl]:18s} {len(d):4d} {len(g):4d} {m:10d}")
            metrics["per_label"][NAMES[lbl]] = dict(det=len(d), gt=len(g), matched=m)
    recall, precision = tot_match / max(tot_gt, 1), len(matched_det) / max(tot_det, 1)
    print(f"  {'TOTAL':18s} {tot_det:4d} {tot_gt:4d} {tot_match:10d}"
          f"   (GT recall {recall:.0%}, det precision {precision:.0%})")
    metrics["objects"] = dict(det=tot_det, gt=tot_gt, matched=tot_match, recall=recall, precision=precision,
                              match_radius=args.match_radius, gt_match=gt_match)

    print("\n== rooms")
    room_places = collections.defaultdict(list)
    room_ids = {r["id"] for r in by_layer["rooms"]}
    place_pos = {p["id"]: p["attributes"]["position"][:2] for p in by_layer["places"]}
    for e in dsg["edges"]:
        for a, b in ((e["source"], e["target"]), (e["target"], e["source"])):
            if a in room_ids and b in place_pos:
                room_places[a].append(b)
    metrics["rooms"] = []
    for r in by_layer["rooms"]:
        a = r["attributes"]
        line = f"  {a.get('name') or r['id']}: position {np.round(a['position'], 2).tolist()}, {len(room_places[r['id']])} places"
        comp = {}
        if gt_rooms:
            comp = collections.Counter(str(true_room(place_pos[p], gt_rooms)) for p in room_places[r["id"]])
            line += "  <- GT rooms: " + ", ".join(f"{k} {v}" for k, v in comp.most_common())
        print(line)
        metrics["rooms"].append(dict(id=r["id"], position=a["position"], n_places=len(room_places[r["id"]]),
                                     gt_room_places=dict(comp)))

    if args.json:
        json.dump(metrics, open(args.json, "w"), indent=1)
        print(f"\nwrote {args.json}")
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
