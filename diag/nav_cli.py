"""diag-nav: navigation tasks and RAG-navigator episodes on saved DSGs (no simulator needed).

  diag-nav tasks  --scenes v000 v001 v002                  -> dataset/tasks/<scene>.jsonl
  diag-nav run    --scenes v000 v001 v002 --room-modes hydra oracle [--k 8] [--model qwen2.5:3b]
                  [--limit N] --out dataset/episodes/clean.jsonl
  diag-nav report dataset/episodes/clean.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys
import time

from diag.dsg import load_dsg, scene_dsg_path
from diag.labels import ERROR_TYPES, label_episode
from diag.llm import Embedder
from diag.nav import NavConfig, run_episode
from diag.paths import DATASET_DIR, VARIANTS_OUT
from diag.tasks import generate_tasks, load_tasks, save_tasks

TASKS_DIR = DATASET_DIR / "tasks"


def load_gt(scene):
    return json.load(open(VARIANTS_OUT / scene / "gt.json"))


def cmd_tasks(a):
    for s in a.scenes:
        ts = generate_tasks(load_gt(s), seed=a.seed)
        p = TASKS_DIR / f"{s}.jsonl"
        save_tasks(ts, p)
        forms = collections.Counter(t.form for t in ts)
        print(f"[{s}] {len(ts)} tasks, {len({t.target_id for t in ts})} targets, forms {dict(forms)} -> {p}")


def cmd_run(a):
    cfg = NavConfig(llm_model=a.model, k=a.k, seed=a.seed)
    emb = Embedder(cfg.embed_model)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    t0 = time.time()
    with open(out, "w") as f:
        for s in a.scenes:
            gt = load_gt(s)
            tasks = load_tasks(TASKS_DIR / f"{s}.jsonl")[: a.limit or None]
            for mode in a.room_modes:
                sg = load_dsg(scene_dsg_path(s), s, mode)
                for t in tasks:
                    ep = run_episode(t, sg, cfg, emb)
                    labels, evidence = label_episode(ep, t, gt, gt, sg, sg)
                    ep.update(labels=labels, evidence=evidence)
                    f.write(json.dumps(ep) + "\n")
                    n += 1
                print(f"[{s}/{mode}] {len(tasks)} episodes ({time.time() - t0:.0f} s)", flush=True)
    print(f"wrote {n} episodes -> {out}")


def report(eps: list[dict]):
    def rate(xs):
        return f"{sum(e['success'] for e in xs) / max(len(xs), 1):6.1%} ({len(xs)})"

    print("== success rate")
    for key in ("room_mode", "scene", "form"):
        groups = collections.defaultdict(list)
        for e in eps:
            groups[(e["room_mode"], e[key]) if key != "room_mode" else e[key]].append(e)
        for k in sorted(groups, key=str):
            print(f"  {str(k):34s} {rate(groups[k])}")
    for mode in sorted({e["room_mode"] for e in eps}):
        fails = [e for e in eps if e["room_mode"] == mode and not e["success"]]
        print(f"\n== {mode}: {len(fails)} failed episodes, label frequency (multi-label)")
        c = collections.Counter(k for e in fails for k, v in e["labels"].items() if v)
        for k in ERROR_TYPES:
            print(f"  {k:22s} {c[k]:4d}")
        sets = collections.Counter(tuple(k for k in ERROR_TYPES if e["labels"][k]) for e in fails)
        print("  label sets:")
        for s, n in sets.most_common():
            print(f"    {n:4d}  {' + '.join(s) or '(none: unexplained)'}")
        succ = [e for e in eps if e["room_mode"] == mode and e["success"]]
        cs = collections.Counter(k for e in succ for k, v in e["labels"].items() if v)
        print(f"  errors present in {len(succ)} SUCCESSFUL episodes: {dict(cs)}")
    lat = sorted(e["llm_latency_s"] for e in eps)
    print(f"\nLLM latency: median {lat[len(lat) // 2]:.2f} s, p95 {lat[int(len(lat) * 0.95)]:.2f} s")


def cmd_report(a):
    report([json.loads(l) for l in open(a.file)])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="diag-nav", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tasks")
    p.add_argument("--scenes", nargs="+", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_tasks)
    p = sub.add_parser("run")
    p.add_argument("--scenes", nargs="+", required=True)
    p.add_argument("--room-modes", nargs="+", default=["hydra", "oracle"], choices=["hydra", "oracle"])
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--model", default="qwen2.5:3b")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("report")
    p.add_argument("file")
    p.set_defaults(fn=cmd_report)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
