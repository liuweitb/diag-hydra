"""diag-attrib demo: walk one failed episode through the whole pipeline, live.

  diag-attrib demo --dataset dataset/episodes/dataset_v2.jsonl [--episode ep00123 | --random SEED]

1. the task and the (possibly corrupted) scene graph the robot used
2. the navigator re-run live (retrieval + the episode's navigator model), reproducing the failure
3. attribution by every method: rules and logistic regression (fitted on the other scene folds),
   the lightweight LLM attributor (live call, Platt map from the other folds' cached outputs),
   and counterfactual oracle replay (live)
4. the ground-truth labels, revealed last
A map of the episode is written to <out>/demo_<episode>.png.
"""
from __future__ import annotations

import math
import pathlib
import time

import numpy as np

from diag.attrib import run as R
from diag.attrib.baselines import LogRegAttributor, RuleAttributor
from diag.attrib.features import episode_graph, feature_matrix
from diag.attrib.llm_attrib import PlattPerType, attribute
from diag.labels import ERROR_TYPES
from diag.llm import DEFAULT_CHAT_MODEL as LLM_MODEL, model_slug

SHORT = dict(stale_graph="stale graph", missed_detection="missed detection", misclassification="misclassification",
             room_segmentation="room segmentation", ambiguous_instruction="ambiguous instr.",
             retrieval_failure="retrieval failure", llm_reasoning="LLM reasoning")
LLM_PROMPT, LLM_READOUT = "few_evidence", "logprob"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def bar(p, width=20):
    n = int(round(p * width))
    return "█" * n + "·" * (width - n)


def h(title):
    print(f"\n\033[1m── {title} {'─' * max(0, 74 - len(title))}\033[0m")


def pick(eps, a):
    if a.episode:
        return next(e for e in eps if e["episode_id"] == a.episode)
    rng = np.random.default_rng(a.random)
    return eps[rng.integers(len(eps))]


def plot(ep, sg, replayed, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from diag.scenes.rooms import scene_rooms

    fig, ax = plt.subplots(figsize=(9, 6), dpi=130)
    for r in scene_rooms(ep["scene"]):
        poly = np.vstack([r.polygon, r.polygon[:1]])
        ax.plot(poly[:, 0], poly[:, 1], color=GRID, lw=2, zorder=0)
        c = r.polygon.mean(0)
        ax.text(c[0], c[1], r.name.replace("_", " "), color=MUTED, ha="center", va="center", fontsize=9, alpha=.8)
    xy = np.array([o.xy for o in sg.objects])
    ax.scatter(xy[:, 0], xy[:, 1], s=14, color="#b8b7b2", zorder=1, label="scene-graph node")
    ret = [r["id"] for r in ep["retrieved"] if r["kind"] == "object"]
    rxy = np.array([sg.obj(i).xy for i in ret if any(o.id == i for o in sg.objects)])
    if len(rxy):
        ax.scatter(rxy[:, 0], rxy[:, 1], s=60, facecolor="none", edgecolor=SERIES[0], lw=2, zorder=2,
                   label=f"retrieved (top {ep['config']['k']})")
    gx, gy = ep["goal"]
    ax.add_patch(plt.Circle((gx, gy), ep["success_radius"], color=SERIES[2], alpha=.15, zorder=1))
    ax.scatter([gx], [gy], marker="*", s=260, color=SERIES[2], edgecolor="white", lw=1.5, zorder=4,
               label="true target (current scene)")
    if ep.get("chosen_position"):
        cx, cy = ep["chosen_position"][:2]
        ax.scatter([cx], [cy], marker="X", s=160, color=SERIES[1], edgecolor="white", lw=1.5, zorder=5,
                   label=f"navigator's choice {ep['chosen_id']}")
        ax.annotate("", (cx, cy), (gx, gy), arrowprops=dict(arrowstyle="-", color=MUTED, ls=":", lw=1))
        ax.text(gx + .3 * (cx - gx), gy + .3 * (cy - gy) + .25, f"{ep['distance_to_goal']:.1f} m", color=INK, fontsize=9)
    ax.set_aspect("equal")
    ax.set_title(f"{ep['episode_id']}: “{ep['instruction']}”", fontsize=11, color=INK, loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(color=GRID, lw=.5, zorder=-1)
    ax.set_xlabel("x (m)", color=MUTED, fontsize=9)
    ax.set_ylabel("y (m)", color=MUTED, fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def demo(a):
    all_eps = R.load_failed(a.dataset)
    ep = pick(all_eps, a)
    folds = R.fold_of(sorted({e["scene"] for e in all_eps}))
    f_ep = folds[ep["scene"]]
    print("Loading scene graphs and tasks ...", flush=True)
    env = R.env_for(all_eps, *R.replay_models(all_eps, fallback=True))
    sg = episode_graph(ep, env["graphs"])

    # 1. task ---------------------------------------------------------------------------------
    h(f"1. Task  ({ep['episode_id']}, robot in scene {ep['scene']}, graph built in {ep['build_scene']}, "
      f"{ep['room_mode']} rooms)")
    print(f"Instruction : \"{ep['instruction']}\"")
    print(f"Scene graph : {len(sg.objects)} object nodes, {len(sg.rooms)} rooms")
    for r in ep["rooms"]:
        print(f"              {r[:110]}{'...' if len(r) > 110 else ''}")
    print("(which errors were injected stays hidden until step 4)")

    # 2. navigator ------------------------------------------------------------------------------
    h(f"2. Navigator: retrieve top-k from the graph, {ep['config']['llm_model']} picks a node (re-run live)")
    for r in ep["retrieved"]:
        mark = "→" if r["id"] == ep["chosen_id"] else " "
        print(f" {mark} [{r['score']:.3f}] {r['text'][:104]}")
    t0 = time.time()
    from diag.attrib.oracle import replay
    live = replay(ep, set(), env)
    reason = (ep.get("llm_parsed") or {}).get("reason", "")
    print(f"\nChosen      : {ep['chosen_id']}  (\"{reason[:90]}\")")
    print(f"Outcome     : drove to it, {ep['distance_to_goal']:.2f} m from the true target "
          f"(success needs ≤ {ep['success_radius']} m) → FAILED")
    print(f"Live re-run : chose {live['chosen_id']} → {'success' if live['success'] else 'failed'} "
          f"({'reproduced' if live['chosen_id'] == ep['chosen_id'] else 'differs from log'}, {time.time() - t0:.1f} s)")

    # 3. attribution ----------------------------------------------------------------------------
    h("3. Why did it fail?  Independent probability per error type")
    print("fitting rules + logistic regression on the other scene folds ...", flush=True)
    X = feature_matrix(all_eps, env["graphs"])
    Y = R.labels_matrix(all_eps)
    tr = np.array([folds[e["scene"]] != f_ep for e in all_eps])
    i_ep = next(i for i, e in enumerate(all_eps) if e["episode_id"] == ep["episode_id"])
    preds = {}
    preds["rules"] = RuleAttributor().fit(X[tr], Y[tr]).predict_proba(X[i_ep:i_ep + 1])[0]
    preds["logistic"] = LogRegAttributor().fit(X[tr], Y[tr]).predict_proba(X[i_ep:i_ep + 1])[0]

    print(f"calling {LLM_MODEL} attributor ({LLM_PROMPT}, {LLM_READOUT} readout) ...", flush=True)
    shots = R.pick_shots([e for e in all_eps if folds[e["scene"]] != f_ep], env["graphs"], 3,
                         np.random.default_rng(int(ep["episode_id"][2:])))
    out = attribute(ep, sg, LLM_MODEL, LLM_READOUT, True, shots)
    raw = np.array([out["probs"][t] for t in ERROR_TYPES])
    cache = R.read_cache(R.cache_dir(a.dataset) / f"llm_{model_slug(LLM_MODEL)}_{LLM_PROMPT}_{LLM_READOUT}.jsonl")
    tr_ids = [i for i, e in enumerate(all_eps) if tr[i] and e["episode_id"] in cache]
    if tr_ids:
        R_tr = np.array([[cache[all_eps[i]["episode_id"]]["probs"][t] for t in ERROR_TYPES] for i in tr_ids])
        preds["LLM"] = PlattPerType().fit(R_tr, Y[tr_ids]).predict_proba(raw[None])[0]
    else:
        preds["LLM"] = raw
    llm_lat = out["latency_s"]

    print("counterfactual oracle replay: fix one stage at a time, re-run the navigator ...", flush=True)
    t0 = time.time()
    orc = {t: replay(ep, {t}, env) for t in ERROR_TYPES}
    preds["oracle replay"] = np.array([float(orc[t]["success"]) for t in ERROR_TYPES])
    orc_lat = time.time() - t0

    names = list(preds)
    print(f"\n{'':20s}" + "".join(f"{n:>24s}" for n in names))
    for j, t in enumerate(ERROR_TYPES):
        print(f"{SHORT[t]:20s}" + "".join(f"   {bar(preds[n][j], 14)} {preds[n][j]:4.2f}" for n in names))
    print(f"\n(LLM call {llm_lat:.1f} s; oracle replay {orc_lat:.1f} s for 7 re-runs, uses ground truth → "
          "a label check, not deployable)")

    # 4. ground truth ---------------------------------------------------------------------------
    h("4. Ground truth")
    true = [t for t in ERROR_TYPES if ep["labels"][t]]
    print(f"Injected    : {', '.join(ep['planned']) or 'nothing (natural failure)'}")
    for op in ep.get("injection_ops", []):
        print(f"              {op}"[:120])
    print(f"Labels      : {', '.join(SHORT[t] for t in true)}")
    print()
    for n in names:
        top = [ERROR_TYPES[j] for j in np.argsort(-preds[n], kind="stable")[:len(true)] if preds[n][j] > 0]
        hit = len(set(top) & set(true))
        ok = {t for t in ERROR_TYPES if preds[n][ERROR_TYPES.index(t)] >= .5}
        print(f"{n:14s} top-{len(true)}: {', '.join(SHORT[t] for t in top) or '—':45s} {hit}/{len(true)} right"
              f"   | p≥0.5: {', '.join(SHORT[t] for t in ok) or '—'}")

    out_dir = pathlib.Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"demo_{ep['episode_id']}.png"
    plot(ep, sg, live, png)
    print(f"\nMap of the episode → {png}")
