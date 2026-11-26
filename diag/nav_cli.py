"""diag-nav: navigation tasks and RAG-navigator episodes on saved DSGs (no simulator needed).

  diag-nav tasks  --scenes v000 v001 v002                  -> dataset/tasks/<scene>.jsonl
  diag-nav run    --scenes v000 v001 v002 --room-modes hydra oracle [--k 8] [--model <chat model>]
                  [--limit N] --out dataset/episodes/clean.jsonl
  diag-nav report dataset/episodes/clean.jsonl
  diag-nav dataset --scenes v000 v001 v002 [--per-category 30] --out dataset/episodes/dataset_v1.jsonl
  diag-nav dataset-report dataset/episodes/dataset_v1.jsonl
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
from diag.llm import DEFAULT_CHAT_MODEL, Embedder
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


def build_env(scenes, cfg, emb):
    from diag.inject import stale_candidates
    gts = {s: load_gt(s) for s in scenes}
    tasks = {s: load_tasks(TASKS_DIR / f"{s}.jsonl") for s in scenes}
    graphs = {(s, m): load_dsg(scene_dsg_path(s), s, m) for s in scenes for m in ("hydra", "oracle")}
    return dict(scenes=list(scenes), gts=gts, tasks=tasks, graphs=graphs, cfg=cfg, emb=emb,
                stale=stale_candidates(list(scenes), gts, tasks))


def cmd_dataset(a):
    """Balanced episode dataset: per planned error category, `per_category` verified episodes."""
    import dataclasses

    import numpy as np

    from diag.inject import CATEGORIES, plan_episode

    cfg = NavConfig(llm_model=a.model, k=a.k, seed=a.seed)
    emb = Embedder(cfg.embed_model)
    env = build_env(a.scenes, cfg, emb)
    rng = np.random.default_rng(a.seed)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0, n = time.time(), 0
    with open(out, "w") as f:
        for cat in CATEGORIES:
            seen, got, tries, rejected_llm = set(), 0, 0, 0
            while got < a.per_category and tries < a.per_category * 40:
                tries += 1
                ctx = plan_episode(cat, rng, env)
                if ctx is None:
                    continue
                key = (ctx.task.id, ctx.sg.scene, ctx.sg.room_mode, json.dumps(ctx.ops, sort_keys=True, default=str))
                if key in seen:
                    continue
                seen.add(key)
                run_cfg = dataclasses.replace(cfg, k=ctx.k, temperature=ctx.temperature,
                                              seed=ctx.llm_seed if ctx.temperature > 0 else cfg.seed)
                ep = run_episode(ctx.task, ctx.sg, run_cfg, emb,
                                 extra_chunks=ctx.extra_chunks, embed_noise=ctx.embed_noise, prompt_hint=ctx.hint)
                labels, evidence = label_episode(ep, ctx.task, ctx.gt_eval, ctx.gt_build, ctx.sg_clean, ctx.sg)
                if "llm_reasoning" in cat and not labels["llm_reasoning"]:
                    rejected_llm += 1      # degraded reasoning did not cause a failure: draw again
                    continue
                ep.update(planned=list(cat), injection_ops=ctx.ops, labels=labels, evidence=evidence,
                          injection_verified={e: labels[e] for e in cat}, episode_id=f"ep{n:05d}")
                f.write(json.dumps(ep, default=str) + "\n")
                got, n = got + 1, n + 1
            extra = f", {rejected_llm} LLM runs rejected" if rejected_llm else ""
            print(f"[{'+'.join(cat) or 'clean':60s}] {got:3d} episodes ({tries} plans tried{extra}, "
                  f"{time.time() - t0:.0f} s)", flush=True)
    print(f"wrote {n} episodes -> {out}")


def dataset_report(eps: list[dict]):
    from diag.inject import CATEGORIES

    print(f"== {len(eps)} episodes, {sum(not e['success'] for e in eps)} failed")
    print(f"\n{'planned category':62s} {'n':>4s} {'succ':>6s} {'verified':>9s}  failed: label-set size 0/1/2/3+")
    for cat in CATEGORIES:
        es = [e for e in eps if tuple(e["planned"]) == cat]
        if not es:
            continue
        ver = sum(all(e["injection_verified"].values()) for e in es) / len(es)
        fails = [e for e in es if not e["success"]]
        sizes = collections.Counter(min(sum(e["labels"].values()), 3) for e in fails)
        print(f"  {'+'.join(cat) or 'clean':60s} {len(es):4d} {sum(e['success'] for e in es) / len(es):6.1%} "
              f"{ver:9.0%}  {sizes[0]:3d}/{sizes[1]:3d}/{sizes[2]:3d}/{sizes[3]:3d}")
    fails = [e for e in eps if not e["success"]]
    sizes = collections.Counter(sum(e["labels"].values()) for e in fails)
    print(f"\n== failed episodes by ground-truth label-set size: "
          + ", ".join(f"{k} errors: {v}" for k, v in sorted(sizes.items())))
    print("== failed episodes per error type (planned+natural / natural only):")
    for t in ERROR_TYPES:
        tot = sum(e["labels"][t] for e in fails)
        nat = sum(e["labels"][t] and t not in e["planned"] for e in fails)
        print(f"  {t:22s} {tot:4d} / {nat:4d}")
    succ = [e for e in eps if e["success"]]
    print(f"== {len(succ)} successful episodes; with >= 1 error present: {sum(any(e['labels'].values()) for e in succ)}"
          f", fully clean: {sum(not any(e['labels'].values()) for e in succ)}")
    ver = collections.Counter()
    tot = collections.Counter()
    for e in eps:
        for k, v in e["injection_verified"].items():
            tot[k] += 1
            ver[k] += v
    print("== injection verified by its label check (planned type -> rate):")
    for k in ERROR_TYPES:
        if tot[k]:
            print(f"  {k:22s} {ver[k] / tot[k]:6.1%} ({ver[k]}/{tot[k]})")


def cmd_dataset_report(a):
    dataset_report([json.loads(l) for l in open(a.file)])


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
    p.add_argument("--model", default=DEFAULT_CHAT_MODEL)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser("report")
    p.add_argument("file")
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("dataset")
    p.add_argument("--scenes", nargs="+", required=True)
    p.add_argument("--per-category", type=int, default=30)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--model", default=DEFAULT_CHAT_MODEL)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_dataset)
    p = sub.add_parser("dataset-report")
    p.add_argument("file")
    p.set_defaults(fn=cmd_dataset_report)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
