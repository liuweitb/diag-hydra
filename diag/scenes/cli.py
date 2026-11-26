"""diag-scene: create, edit-check and build scene variants of the AWS small house.

  diag-scene list-models [--variant v001] [--all]   models (name, class, pose, room) in base or a variant
  diag-scene catalog                                AWS models that can be used with `op: add`
  diag-scene rooms [--plot rooms.png]               room polygons + which objects fall in each
  diag-scene random v003 --seed 3 [--moves 2 ...]   write a seeded random spec to scenes/specs/v003.yaml
  diag-scene build v001 [v002 ...] | --all          spec -> dataset/scenes/<id>/{world.sdf,gt.json,preview.png}
  diag-scene diff v000 v001                         object-level differences between two built variants
  diag-scene verify-dsg v001 | --all               were the changes captured in the variant's Hydra DSG?
"""
from __future__ import annotations

import argparse
import json
import sys

from diag.paths import AWS_MODELS, BASE_WORLD, SPECS_DIR, VARIANTS_OUT
from diag.scenes import sdf, variant as V
from diag.scenes.rooms import load_rooms, room_of


def _world_text(vid):
    if vid is None:
        return BASE_WORLD.read_text()
    p = VARIANTS_OUT / vid / "world.sdf"
    if not p.exists():
        sys.exit(f"{p} not found: run `diag-scene build {vid}` first")
    return p.read_text()


def cmd_list_models(a):
    rooms = load_rooms()
    print(f"{'name':28s} {'class':18s} {'x':>7s} {'y':>7s} {'z':>6s} {'yaw':>6s}  {'room':12s} flags")
    for m in sdf.parse_models(_world_text(a.variant)):
        if not (m.is_object or a.all):
            continue
        pre = V.model_prefix(m.name)
        flags = ",".join(f for f, ok in (("movable", pre in V.MOVABLE_PREFIXES),
                                         ("removable", pre in V.REMOVABLE_PREFIXES)) if ok)
        x, y, z, _, _, yaw = m.pose
        print(f"{m.name:28s} {m.cls:18s} {x:7.2f} {y:7.2f} {z:6.2f} {yaw:6.2f}  {str(room_of(m.xy, rooms)):12s} {flags}")


def cmd_catalog(a):
    base = sdf.parse_models(BASE_WORLD.read_text())
    print(f"{'uri (for op: add)':24s} {'class':18s} {'default z':>9s}  in random generator")
    for d in sorted(AWS_MODELS.iterdir()):
        short = V.short_uri(d.name)
        pre = V.model_prefix(short)
        if pre is None:
            continue
        label = sdf.label_for_model(short)
        if label not in sdf.OBJECT_LABELS:
            continue
        z = V._default_z(base, d.name)
        print(f"{short:24s} {sdf.LABEL_NAMES[label]:18s} {z:9.3f}  {'yes' if short in V.ADDABLE else ''}")


def cmd_rooms(a):
    rooms = load_rooms()
    objs = V.gt_objects(BASE_WORLD.read_text(), rooms)
    for r in rooms + [None]:
        rid = r.id if r else None
        members = [o for o in objs if o["room"] == rid]
        if r or members:
            print(f"{str(rid):12s} {len(members):3d} objects: " + ", ".join(f"{o['id']}({o['cls']})" for o in members))
    if a.plot:
        gt = dict(variant="base", description="room polygons", rooms=[dict(id=r.id, polygon=r.polygon.tolist())
                                                                       for r in rooms],
                  objects=[dict(o, status="unchanged") for o in objs], removed=[])
        V.plot_variant(gt, V.FreeSpace(), a.plot)
        print(f"wrote {a.plot}")


def cmd_random(a):
    out = V.spec_path(a.id)
    if out.exists() and not a.force:
        sys.exit(f"{out} exists (use --force to overwrite)")
    spec = V.random_spec(a.id, a.seed, BASE_WORLD.read_text(), load_rooms(), V.FreeSpace(),
                         n_move=a.moves, n_remove=a.removes, n_add=a.adds, n_duplicate=a.duplicates, n_swap=a.swaps)
    V.dump_spec(spec, out)
    print(f"wrote {out}")
    print(out.read_text())


def cmd_build(a):
    ids = sorted(p.stem for p in SPECS_DIR.glob("*.yaml")) if a.all else a.ids
    if not ids:
        sys.exit("nothing to build")
    rooms, fs = load_rooms(), V.FreeSpace()
    bad = 0
    for vid in ids:
        try:
            spec = V.load_spec(vid)
            out, gt, warns = V.build_variant(spec, rooms=rooms, fs=fs, plot=not a.no_plot)
        except V.SpecError as e:
            print(f"[{vid}] SPEC ERROR: {e}")
            bad += 1
            continue
        n_ch = len({c['id'] for c in gt['changes']})
        print(f"[{vid}] {len(gt['objects'])} objects ({len(gt['removed'])} removed vs base, {n_ch} changed) -> {out}")
        for w in warns:
            print(f"[{vid}]   WARNING {w}")
    sys.exit(1 if bad else 0)


def cmd_verify_dsg(a):
    """Did Hydra pick up the variant's changes? Changed objects should have a same-class DSG node at the
    new spot; removed objects should not have one at their old spot."""
    import math

    from diag.dsg import load_dsg, scene_dsg_path

    ids = sorted(p.parent.parent.parent.name for p in VARIANTS_OUT.glob("*/hydra/backend/dsg.json")) if a.all else a.ids
    for vid in ids:
        gt = json.load(open(VARIANTS_OUT / vid / "gt.json"))
        sg = load_dsg(scene_dsg_path(vid), vid, "oracle")

        def nearest(xy, label):
            d = [math.dist(xy, o.xy) for o in sg.objects if o.label == label]
            return min(d) if d else math.inf

        seen = missing = 0
        notes = []
        for o in gt["objects"]:
            if o["status"] == "unchanged":
                continue
            d = nearest(o["pose"][:2], o["label"])
            if d < a.radius:
                seen += 1
            else:
                missing += 1
                notes.append(f"{o['status']} {o['id']} ({o['cls']}) not detected at new spot (nearest {d:.2f} m)")
        ghosts = 0
        for o in gt["removed"]:
            d = nearest(o["pose"][:2], o["label"])
            if d < 0.5:
                ghosts += 1
                notes.append(f"removed {o['id']} ({o['cls']}): a same-class node is still {d:.2f} m from its old spot")
        print(f"[{vid}] changed objects detected at new spot: {seen}/{seen + missing}; "
              f"removed objects with a node left behind: {ghosts}/{len(gt['removed'])}")
        for n in notes:
            print(f"[{vid}]   {n}")


def cmd_diff(a):
    ga, gb = (json.load(open(VARIANTS_OUT / v / "gt.json")) for v in (a.a, a.b))
    for d in V.diff_gt(ga, gb):
        print(d)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="diag-scene", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list-models")
    p.add_argument("--variant", default=None, help="a built variant id (default: base world)")
    p.add_argument("--all", action="store_true", help="include walls, doors, floor, ...")
    p.set_defaults(fn=cmd_list_models)
    sub.add_parser("catalog").set_defaults(fn=cmd_catalog)
    p = sub.add_parser("rooms")
    p.add_argument("--plot", default=None)
    p.set_defaults(fn=cmd_rooms)
    p = sub.add_parser("random")
    p.add_argument("id")
    p.add_argument("--seed", type=int, required=True)
    for k, d in (("moves", 2), ("removes", 1), ("adds", 1), ("duplicates", 1), ("swaps", 1)):
        p.add_argument(f"--{k}", type=int, default=d)
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_random)
    p = sub.add_parser("build")
    p.add_argument("ids", nargs="*")
    p.add_argument("--all", action="store_true")
    p.add_argument("--no-plot", action="store_true")
    p.set_defaults(fn=cmd_build)
    p = sub.add_parser("verify-dsg")
    p.add_argument("ids", nargs="*")
    p.add_argument("--all", action="store_true", help="every variant that has a DSG")
    p.add_argument("--radius", type=float, default=1.0)
    p.set_defaults(fn=cmd_verify_dsg)
    p = sub.add_parser("diff")
    p.add_argument("a")
    p.add_argument("b")
    p.set_defaults(fn=cmd_diff)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
