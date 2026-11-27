"""diag-scene: create, review and build scene variants of the AWS small house.

  diag-scene list-models [--variant v001] [--all]   models (name, class, pose, room, group, what it rests on)
  diag-scene catalog                                AWS models that can be used with `op: add`
  diag-scene rooms [--plot rooms.png]               regions, their base room function, and the objects in each
  diag-scene layouts [function]                     curated room layouts (scenes/layouts.yaml) and the regions they use
  diag-scene plans [function]                       every valid room plan (which room goes in which region)
  diag-scene preview-layout bedroom/alcove | --all  check one layout inside a full house -> dataset/layouts/*.png
  diag-scene compose v013 --seed 13 [--set bedroom=alcove]   seeded random room plan -> spec
  diag-scene build v001 [v002 ...] | --all [--strict]   spec -> dataset/scenes/<id>/{world.sdf,gt.json,preview.png,map.*}
  diag-scene diff v000 v001                         object-level differences between two built variants
  diag-scene verify-dsg v001 | --all                were the changes captured in the variant's Hydra DSG?
"""
from __future__ import annotations

import argparse
import json
import sys

from diag.paths import AWS_MODELS, BASE_WORLD, DATASET_DIR, SPECS_DIR, VARIANTS_OUT
from diag.scenes import checks as C
from diag.scenes import sdf, variant as V
from diag.scenes.rooms import load_rooms, room_of

ROOM_VIEW = {"west": ((-9.6, -2.2), (-5.8, 3.4)), "west_north": ((-9.6, -2.2), (-1.8, 3.4)),
             "west_south": ((-9.6, -2.2), (-5.8, -1.2)), "centre": ((-2.7, 5.0), (-5.8, 2.2)),
             "alcove": ((-2.7, 5.0), (1.0, 5.8)), "east": ((4.3, 9.6), (-5.8, 3.4))}


def _world_text(vid):
    if vid is None:
        return BASE_WORLD.read_text()
    p = VARIANTS_OUT / vid / "world.sdf"
    if not p.exists():
        sys.exit(f"{p} not found: run `diag-scene build {vid}` first")
    return p.read_text()


def _print_issues(tag, issues):
    for i in issues:
        print(f"[{tag}]   {'PROBLEM' if i.severity == 'problem' else 'note   '} {i}")


def cmd_list_models(a):
    rooms = load_rooms()
    lib = V.load_library()
    group_of = {n: g for g, names in lib.groups.items() for n in names}
    text = _world_text(a.variant)
    models = sdf.parse_models(text)
    sup = V.support_map([m for m in models if m.is_object or m.cls == "carpet"], V.house_for(BASE_WORLD.read_text()))
    print(f"{'name':26s} {'class':17s} {'x':>6s} {'y':>6s} {'z':>5s} {'yaw':>6s}  {'room':11s} {'group':12s} notes")
    for m in models:
        if not (m.is_object or a.all):
            continue
        x, y, z, _, _, yaw = m.pose
        notes = []
        if m.name in sup:
            notes.append(f"on {sup[m.name]}")
        for flag, prefixes in (("built-in", C.FIXED), ("wall-mounted", C.WALL_MOUNTED), ("against wall", C.WALL_BACKED)):
            if m.name.startswith(prefixes) and not (flag == "wall-mounted" and m.name in sup):
                notes.append(flag)
                break
        print(f"{m.name:26s} {m.cls:17s} {x:6.2f} {y:6.2f} {z:5.2f} {yaw:6.2f}  {str(room_of(m.xy, rooms)):11s} "
              f"{group_of.get(m.name, ''):12s} {', '.join(notes)}")


def cmd_catalog(a):
    base = sdf.parse_models(BASE_WORLD.read_text())
    print(f"{'uri (for op: add)':24s} {'class':18s} {'default z':>9s}  front")
    for d in sorted(AWS_MODELS.iterdir()):
        short = V.short_uri(d.name)
        if V.model_prefix(short) is None:
            continue
        label = sdf.label_for_model(short)
        if label not in sdf.OBJECT_LABELS:
            continue
        fp = C.front_prefix(short)
        front = {(0, -1): "-y", (0, 1): "+y", (1, 0): "+x", (-1, 0): "-x"}[C.FRONT[fp]] if fp else ""
        print(f"{short:24s} {sdf.LABEL_NAMES[label]:18s} {V._default_z(base, d.name):9.3f}  {front}")


def cmd_rooms(a):
    from diag.scenes import preview

    rooms = load_rooms()
    base = BASE_WORLD.read_text()
    objs = V.gt_objects(base, rooms)
    for r in rooms + [None]:
        rid = r.id if r else None
        members = [o for o in objs if o["room"] == rid and (r is None or r.contains(o["pose"]))]
        if r or members:
            print(f"{str(r.region if r else None):11s} {str(rid):12s} {len(members):3d} objects: "
                  + ", ".join(f"{o['id']}({o['cls']})" for o in members if r is None or r.contains(o["pose"])))
    if a.plot:
        b = V.evaluate(dict(id="base", description="regions and their functions in the unmodified house", ops=[]), base)
        preview.plot_variant(b.gt, b.text, base, V.house_for(base), b.tour, a.plot)
        print(f"wrote {a.plot}")


def cmd_layouts(a):
    lib = V.load_library()
    if not a.function:
        print("groups (first member = anchor; things resting on members move along):")
        for g, names in lib.groups.items():
            print(f"  {g:12s} {', '.join(names)}")
        print()
    for f, lays in lib.layouts.items():
        if a.function and f != a.function:
            continue
        print(f"{f}:")
        for name, lay in lays.items():
            print(f"  {name:20s} {'+'.join(lay['regions']):22s} {len(lay['ops']):2d} ops  {lay['description']}")
    if not a.function:
        plans = V.room_plans(lib)
        print(f"\n{len(plans)} valid room plans (every region used once; bedroom, living room, kitchen and gym "
              f"present; no furniture placed twice). List them with `diag-scene plans`.")


def cmd_plans(a):
    from diag.scenes.rooms import base_functions

    lib = V.load_library()
    regions = list(base_functions())
    plans = V.room_plans(lib)
    print("  ".join(f"{r:16s}" for r in regions))
    for p in plans:
        where = {r: f"{f}/{n}" for f, n in p.items() for r in lib.layout(f, n)["regions"]}
        if a.function and not any(k.startswith(a.function + "/") for k in where.values()):
            continue
        print("  ".join(f"{where[r]:16s}" for r in regions))
    print(f"{len(plans)} plans")


def cmd_preview_layout(a):
    """Preview a layout inside a complete house: the other rooms are filled in with the first problem-free
    room plan that uses it (seeded), so relocation layouts (bedroom/alcove, ...) can be checked too."""
    from diag.scenes import preview

    lib = V.load_library()
    items = [f"{f}/{n}" for f, lays in lib.layouts.items() for n in lays if n != "base"] if a.all else a.layouts
    if not items:
        sys.exit("give function/layout names (e.g. bedroom/bed_west) or --all")
    base = BASE_WORLD.read_text()
    out_dir = DATASET_DIR / "layouts"
    out_dir.mkdir(parents=True, exist_ok=True)
    bad = 0
    for item in items:
        f, _, name = item.partition("/")
        try:
            lay = lib.layout(f, name)
            try:
                spec = V.compose_spec(f"{f}__{name}", 0, base, lib, fixed={f: name}, p_base=50.0, tries=20)
            except RuntimeError:            # nothing problem-free: show the plainest plan with its problems
                plan = min((p for p in V.room_plans(lib) if p.get(f) == name),
                           key=lambda p: sum(n != "base" for n in p.values()))
                spec = dict(id=f"{f}__{name}", layouts={k: v for k, v in plan.items() if v != "base"}, ops=[])
            spec["description"] = lay["description"]
            b = V.evaluate(spec, base, lib)
        except (V.SpecError, ValueError) as e:
            print(f"[{item}] SPEC ERROR: {e}")
            bad += 1
            continue
        b.gt["issues"] = [i.as_dict() for i in b.issues]
        path = out_dir / f"{f}__{name}.png"
        view = None if a.full or len(lay["regions"]) != 1 else ROOM_VIEW.get(lay["regions"][0])
        if len(lay["regions"]) == 2 and set(lay["regions"]) == {"west_north", "west_south"} and not a.full:
            view = ROOM_VIEW["west"]
        others = ", ".join(f"{k}={v}" for k, v in spec["layouts"].items() if k != f) or "rest unchanged"
        preview.plot_variant(b.gt, b.text, base, V.house_for(base), b.tour, path,
                             title=f"{item}: {lay['description']}  [{others}]", view=view)
        n_prob = sum(i.severity == "problem" for i in b.issues)
        bad += n_prob > 0
        print(f"[{item}] with {others}: {n_prob} problems, {len(b.issues) - n_prob} notes -> {path}")
        _print_issues(item, b.issues)
    sys.exit(1 if bad else 0)


def cmd_compose(a):
    out = V.spec_path(a.id)
    if out.exists() and not a.force:
        sys.exit(f"{out} exists (use --force to overwrite)")
    try:
        spec = V.compose_spec(a.id, a.seed, BASE_WORLD.read_text(),
                              fixed=dict(s.split("=", 1) for s in a.set), p_base=a.p_base, tries=a.tries,
                              log=lambda m: print("  " + m))
    except RuntimeError as e:
        sys.exit(str(e))
    if a.description:
        spec["description"] = a.description
    V.dump_spec(spec, out)
    print(f"wrote {out}")
    print(out.read_text())


def cmd_build(a):
    ids = sorted(p.stem for p in SPECS_DIR.glob("*.yaml")) if a.all else a.ids
    if not ids:
        sys.exit("nothing to build")
    lib = V.load_library()
    bad = 0
    for vid in ids:
        try:
            spec = V.load_spec(vid)
            out, gt, issues = V.build_variant(spec, plot=not a.no_plot, lib=lib)
        except V.SpecError as e:
            print(f"[{vid}] SPEC ERROR: {e}")
            bad += 1
            continue
        n_ch = sum(o["status"] != "unchanged" for o in gt["objects"])
        n_prob = sum(i.severity == "problem" for i in issues)
        plan = ", ".join(f"{r}={f}" for r, f in gt["room_plan"].items())
        print(f"[{vid}] rooms: {plan}")
        print(f"[{vid}] {len(gt['objects'])} objects ({n_ch} changed, {len(gt['removed'])} removed vs base); "
              f"{n_prob} problems, {len(issues) - n_prob} notes -> {out}")
        if gt.get("retired_dsg"):
            print(f"[{vid}]   world changed: its old DSG/summary was moved to {gt['retired_dsg']} (re-run the tour)")
        _print_issues(vid, issues)
        bad += a.strict and n_prob > 0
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
    p = sub.add_parser("layouts")
    p.add_argument("function", nargs="?")
    p.set_defaults(fn=cmd_layouts)
    p = sub.add_parser("plans")
    p.add_argument("function", nargs="?", help="only plans with a non-base layout of this room function")
    p.set_defaults(fn=cmd_plans)
    p = sub.add_parser("preview-layout")
    p.add_argument("layouts", nargs="*", help="function/layout, e.g. bedroom/alcove")
    p.add_argument("--all", action="store_true")
    p.add_argument("--full", action="store_true", help="whole house instead of a zoom on the room")
    p.set_defaults(fn=cmd_preview_layout)
    p = sub.add_parser("compose")
    p.add_argument("id")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--set", action="append", default=[], metavar="FUNCTION=LAYOUT", help="fix a room's layout")
    p.add_argument("--p-base", type=float, default=0.15, help="weight factor per room kept as is")
    p.add_argument("--description", default=None)
    p.add_argument("--tries", type=int, default=50)
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_compose)
    p = sub.add_parser("build")
    p.add_argument("ids", nargs="*")
    p.add_argument("--all", action="store_true")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--strict", action="store_true", help="exit 1 if any variant has a problem")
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
    try:
        a.fn(a)
    except V.SpecError as e:
        sys.exit(f"SPEC ERROR: {e}")


if __name__ == "__main__":
    main()
