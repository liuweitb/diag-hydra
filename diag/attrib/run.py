"""diag-attrib: run and evaluate error-attribution methods on a saved episode dataset.

  diag-attrib llm    --dataset D --model <chat model> --prompt zero|few|evidence|few_evidence --readout verbal|logprob
  diag-attrib oracle --dataset D [--shapley N]
  diag-attrib report --dataset D [--out docs/results]
  diag-attrib sim-demo --dataset D [--episode ID] [--no-gui]   (the same episode driven in Gazebo)
  diag-attrib demo   --dataset D [--episode ID | --random SEED]   (one failed episode, end to end, live)

Expensive outputs (LLM attributions, oracle replays) are cached per episode in
dataset/attrib/<dataset name>/*.jsonl, so `report` regenerates every table and figure without
re-running models. Evaluation uses failed episodes only, with scene-grouped cross-validation: an
episode's fold is that of the scene the robot is in, so the scenes, tasks and few-shot examples of a
test fold are never seen when fitting/calibrating on the other folds.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

from diag.labels import ERROR_TYPES
from diag.llm import DEFAULT_CHAT_MODEL, model_slug
from diag.paths import DATASET_DIR

N_FOLDS = 4
SUBSET_SEED = 0


# --- data --------------------------------------------------------------------------------------
def load_failed(path) -> list[dict]:
    return [e for e in map(json.loads, open(path)) if not e["success"]]


def cache_dir(dataset) -> pathlib.Path:
    d = DATASET_DIR / "attrib" / pathlib.Path(dataset).stem
    d.mkdir(parents=True, exist_ok=True)
    return d


def fold_of(scenes: list[str]) -> dict[str, int]:
    rng = np.random.default_rng(SUBSET_SEED)
    order = list(rng.permutation(sorted(scenes)))
    return {str(s): i % N_FOLDS for i, s in enumerate(order)}


def labels_matrix(eps):
    return np.array([[e["labels"][t] for t in ERROR_TYPES] for e in eps], int)


def subset(eps, n):
    """Stratified (by planned category) deterministic subset of failed episodes for costly methods."""
    if not n or n >= len(eps):
        return eps
    rng = np.random.default_rng(SUBSET_SEED)
    by = {}
    for e in eps:
        by.setdefault(tuple(e["planned"]), []).append(e)
    out = []
    while len(out) < n:
        for cat in sorted(by):
            if by[cat] and len(out) < n:
                out.append(by[cat].pop(rng.integers(len(by[cat]))))
    return sorted(out, key=lambda e: e["episode_id"])


def replay_models(eps, nav_model=None, embed_model=None, fallback=False):
    """(navigator, embedding model) for re-running logged episodes (oracle replay, demos).

    Default: the models recorded in the episodes, so replays reproduce the log. If the configured LLM
    backend does not serve them (e.g. dataset_v2 = Ollama llama3.2:3b + nomic-embed-text on the OpenAI
    API), raise, or with `fallback` use the backend's default models and say so: the re-run is then a
    different navigator, and its choices can differ from the log."""
    from diag import llm
    cfg = eps[0].get("config", {}) if eps else {}
    nav, emb = nav_model or cfg.get("llm_model"), embed_model or cfg.get("embed_model")
    missing = [(m, k) for m, k in ((nav, "chat"), (emb, "embed")) if m and llm.serves(m, k) is False]
    if not missing:
        return nav, emb
    what = ", ".join(f"{m} ({k}: {llm.CHAT_URL if k == 'chat' else llm.EMBED_URL})" for m, k in missing)
    if not fallback:
        raise SystemExit(
            f"The episodes were recorded with models the configured backend does not serve: {what}.\n"
            "Serve them (DIAG_LLM_BACKEND=ollama, or DIAG_MODEL_ALIASES to a provider that hosts them), or pass "
            "--nav-model/--embed-model to replay with other models (a different navigator: results are "
            "stored separately), or build a dataset with the current navigator (diag-nav dataset).")
    nav = nav if (nav, "chat") not in missing else llm.DEFAULT_CHAT_MODEL
    emb = emb if (emb, "embed") not in missing else llm.DEFAULT_EMBED_MODEL
    print(f"NOTE: backend does not serve {what}; re-running with {nav} + {emb} instead, so live choices "
          "can differ from the logged episode.", flush=True)
    return nav, emb


def env_for(eps, nav_model=None, embed_model=None):
    """Graphs, ground truth, tasks and the replay models. nav/embed default to the logged ones."""
    from diag.dsg import load_dsg, scene_dsg_path
    from diag.llm import Embedder
    from diag.nav_cli import TASKS_DIR, load_gt
    from diag.scenes.rooms import scene_rooms
    from diag.tasks import load_tasks

    scenes = sorted({e["scene"] for e in eps} | {e["build_scene"] for e in eps})
    logged = eps[0].get("config", {}) if eps else {}
    return dict(graphs={(s, m): load_dsg(scene_dsg_path(s), s, m) for s in scenes for m in ("hydra", "oracle")},
                gts={s: load_gt(s) for s in scenes}, rooms={s: scene_rooms(s) for s in scenes},
                emb=Embedder(embed_model or logged.get("embed_model")),
                nav_model=nav_model if nav_model and nav_model != logged.get("llm_model") else None,
                task_by_id={t.id: t for s in scenes for t in load_tasks(TASKS_DIR / f"{s}.jsonl")})


def read_cache(path) -> dict:
    return {r["episode_id"]: r for r in map(json.loads, open(path))} if path.exists() else {}


# --- commands ----------------------------------------------------------------------------------
def pick_shots(train_eps, graphs, n_shots, rng):
    """Few-shot examples from the training folds: one single-error example per randomly drawn type."""
    from diag.attrib.features import episode_graph
    singles = [e for e in train_eps if sum(e["labels"].values()) == 1]
    types = list(rng.permutation(ERROR_TYPES))
    shots = []
    for t in types:
        cands = [e for e in singles if e["labels"][t]]
        if cands and len(shots) < n_shots:
            e = cands[rng.integers(len(cands))]
            shots.append((e, episode_graph(e, graphs)))
    return shots


def cmd_llm(a):
    from diag.attrib.features import episode_graph
    from diag.attrib.llm_attrib import attribute

    all_eps = load_failed(a.dataset)
    eps = subset(all_eps, a.subset)
    env = env_for(all_eps)
    folds = fold_of(sorted({e["scene"] for e in all_eps}))
    name = f"llm_{model_slug(a.model)}_{a.prompt}_{a.readout}"
    path = cache_dir(a.dataset) / f"{name}.jsonl"
    done = read_cache(path)
    few, evid = a.prompt in ("few", "few_evidence"), a.prompt in ("evidence", "few_evidence")
    t0 = time.time()
    with open(path, "a") as f:
        for i, e in enumerate(eps):
            if e["episode_id"] in done:
                continue
            shots = ()
            if few:
                train = [x for x in all_eps if folds[x["scene"]] != folds[e["scene"]]]
                shots = pick_shots(train, env["graphs"], a.shots, np.random.default_rng(int(e["episode_id"][2:])))
            r = attribute(e, episode_graph(e, env["graphs"]), a.model, a.readout, evid, shots)
            r.update(episode_id=e["episode_id"], model=a.model, prompt=a.prompt, readout=a.readout)
            f.write(json.dumps(r) + "\n")
            f.flush()
            if (i + 1) % 50 == 0:
                print(f"[{name}] {i + 1}/{len(eps)} ({time.time() - t0:.0f} s)", flush=True)
    print(f"[{name}] done -> {path}")


def cmd_oracle(a):
    from diag.attrib.oracle import shapley, single_stage

    all_eps = load_failed(a.dataset)
    nav, emb = replay_models(all_eps, a.nav_model, a.embed_model)
    env = env_for(all_eps, nav, emb)
    logged = all_eps[0]["config"]
    tag = "" if (nav, emb) == (logged["llm_model"], logged["embed_model"]) else f"_{model_slug(nav)}_{model_slug(emb)}"
    path = cache_dir(a.dataset) / f"oracle_single{tag}.jsonl"
    done = read_cache(path)
    t0 = time.time()
    with open(path, "a") as f:
        for i, e in enumerate(all_eps):
            if e["episode_id"] in done:
                continue
            r = single_stage(e, env)
            f.write(json.dumps(dict(episode_id=e["episode_id"], **r)) + "\n")
            f.flush()
            if (i + 1) % 100 == 0:
                print(f"[oracle] {i + 1}/{len(all_eps)} ({time.time() - t0:.0f} s)", flush=True)
    if a.shapley:
        path = cache_dir(a.dataset) / f"oracle_shapley{tag}.jsonl"
        done = read_cache(path)
        multi = [e for e in subset(all_eps, a.shapley * 3) if sum(e["labels"].values()) >= 2][: a.shapley]
        with open(path, "a") as f:
            for e in multi:
                if e["episode_id"] not in done:
                    f.write(json.dumps(dict(episode_id=e["episode_id"], **shapley(e, env))) + "\n")
                    f.flush()
    print(f"[oracle] done ({time.time() - t0:.0f} s)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="diag-attrib", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("llm")
    p.add_argument("--dataset", required=True)
    p.add_argument("--model", default=DEFAULT_CHAT_MODEL)
    p.add_argument("--prompt", choices=["zero", "few", "evidence", "few_evidence"], default="zero")
    p.add_argument("--readout", choices=["verbal", "logprob"], default="verbal")
    p.add_argument("--shots", type=int, default=3)
    p.add_argument("--subset", type=int, default=0, help="stratified subset of failed episodes (0 = all)")
    p.set_defaults(fn=cmd_llm)
    p = sub.add_parser("oracle")
    p.add_argument("--dataset", required=True)
    p.add_argument("--shapley", type=int, default=0, help="also exact Shapley on N multi-error episodes")
    p.add_argument("--nav-model", help="replay navigator (default: the one logged in the episodes)")
    p.add_argument("--embed-model", help="replay embedding model (default: the logged one)")
    p.set_defaults(fn=cmd_oracle)
    p = sub.add_parser("report")
    p.add_argument("--dataset", required=True)
    p.add_argument("--subset", type=int, default=0)
    p.add_argument("--out", default="docs/results")
    p.set_defaults(fn=lambda a: __import__("diag.attrib.report", fromlist=["x"]).report(a))
    p = sub.add_parser("demo", help="walk one failed episode through navigator + all attribution methods, live")
    p.add_argument("--dataset", required=True)
    p.add_argument("--episode", help="episode id, e.g. ep00123 (default: random failed episode)")
    p.add_argument("--random", type=int, default=0, help="seed for picking a random failed episode")
    p.add_argument("--out", default="docs/results")
    p.set_defaults(fn=lambda a: __import__("diag.attrib.demo", fromlist=["x"]).demo(a))
    p = sub.add_parser("sim-demo", help="replay one failed episode with a mobile robot in Gazebo (needs ROS sourced)")
    p.add_argument("--dataset", required=True)
    p.add_argument("--episode", default="ep00320")
    p.add_argument("--start", default="0.0,0.0,0.0", help="robot start x,y,yaw")
    p.add_argument("--speed", type=float, default=0.6)
    p.add_argument("--no-gui", dest="gui", action="store_false")
    p.add_argument("--robot", choices=["tiago", "rig"], default="tiago",
                   help="TIAGo (needs scripts/setup_tiago.sh once) or the floating camera rig")
    p.add_argument("--compose-only", action="store_true", help="only re-render the GIF from the last recording")
    p.add_argument("--out", default="docs/results")
    p.set_defaults(fn=lambda a: __import__("diag.attrib.sim_demo", fromlist=["x"]).sim_demo(a))
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
