"""(d) Counterfactual oracle replay: replace pipeline stages by ground-truth oracles and re-run.

Oracle per error type (uses ground truth: an upper bound / label check, not a deployable method):

  stale_graph           target and reference nodes moved to their positions in the CURRENT scene (nodes of
                        objects new in the current scene are added, vanished ones removed)
  missed_detection      removed nodes restored; target / references never detected get a node at their pose
  misclassification     injected relabels undone
  room_segmentation     rooms from the hand-labelled polygons (hydra mode) / injected room edits undone (oracle)
  ambiguous_instruction the original, unambiguous instruction
  retrieval_failure     the target's node is forced into the retrieved candidates
  llm_reasoning         the reasoner picks the highest-scoring retrieved node that fits the instruction in the
                        graph (no hint, greedy); falls back to the navigator's choice if none fits

`replay(ep, oracles, env)` re-runs the navigator with a set of oracles; with oracles = {} it reproduces the
original episode. Single-stage attribution: P(e) = 1 if fixing e alone turns the failure into a success.
Shapley attribution: v(S) = success with oracle set S, Shapley value over the 7 stages.
"""
from __future__ import annotations

import dataclasses
import itertools
import math

import numpy as np

from diag import llm
from diag.dsg import ORACLE_ROOM_NAMES, ObjectNode, RoomNode, match_to_gt
from diag.inject import apply_ops
from diag.labels import ERROR_TYPES, dsg_matches
from diag.nav import Chunk, NavConfig, build_prompt, retrieve, schema, serialize
from diag.scenes.rooms import room_of, unique_rooms
from diag.tasks import Task

GRAPH_SKIP = {"missed_detection", "misclassification", "room_segmentation"}


def _gt(env, scene):
    return {o["id"]: o for o in env["gts"][scene]["objects"]}


def _room_for(sg, xy, rooms_poly):
    if sg.room_mode == "oracle":
        return room_of(xy, rooms_poly)
    near = sorted(sg.objects, key=lambda o: math.dist(o.xy, xy))
    return near[0].room if near else None


def _new_node(sg, g, rooms_poly):
    oid = f"X{len(sg.objects)}"
    sg.objects.append(ObjectNode(id=oid, dsg_id=-1, label=g["label"], position=list(g["pose"][:3]),
                                 bbox_dims=[0, 0, 0], last_seen_s=sg.end_time_s, support=0,
                                 room=_room_for(sg, g["pose"][:2], rooms_poly)))
    return oid


def episode_task(ep, env, oracles) -> Task:
    """The task as given in the episode, or the original unambiguous one under the ambiguity oracle."""
    tid = ep["task_id"]
    if "ambiguous_instruction" in oracles and ":amb-" in tid:
        return env["task_by_id"][tid.split(":amb-")[0]]
    t = env["task_by_id"].get(tid.split(":amb-")[0])
    return dataclasses.replace(t, id=tid, instruction=ep["instruction"], qualifiers=ep["qualifiers"],
                               target_ids=ep["target_ids"], form=ep["form"])


def oracle_graph(ep, env, oracles, task):
    build, scene, mode = ep["build_scene"], ep["scene"], ep["room_mode"]
    clean = env["graphs"][(build, mode)]
    sg = apply_ops(clean, ep.get("injection_ops", []), skip=GRAPH_SKIP & set(oracles))
    # rooms as they were when the graph was built; an up-to-date (stale-graph oracle) graph also knows
    # where the rooms are now, which differs when the scenes put a room function in different regions
    fresh = "stale_graph" in oracles and build != scene and \
        [(r.region, r.id) for r in env["rooms"][build]] != [(r.region, r.id) for r in env["rooms"][scene]]
    rooms_poly = env["rooms"][scene if "stale_graph" in oracles else build]
    if ("room_segmentation" in oracles and mode == "hydra") or (fresh and sg.room_mode == "oracle"):
        sg.rooms = [RoomNode(rid, ORACLE_ROOM_NAMES.get(rid, name), [*map(float, c), 1.5])
                    for rid, name, c in unique_rooms(rooms_poly)]
        sg.room_mode = "oracle"
        for o in sg.objects:
            o.room = room_of(o.xy, rooms_poly)
    match = match_to_gt(clean, env["gts"][build]["objects"])
    present = {o.id for o in sg.objects}
    relevant = [task.target_id] + list(task.ref_ids)
    gb, ge = _gt(env, build), _gt(env, scene)
    node_of = {}
    for gid in relevant:
        n = match.get(gid)
        node_of[gid] = n if n in present else None
    if "missed_detection" in oracles:
        for gid in relevant:
            if node_of[gid] is None and gid in gb:
                node_of[gid] = _new_node(sg, gb[gid], rooms_poly)
    if "stale_graph" in oracles and build != scene:
        for gid in relevant:
            if gid in ge and node_of[gid] is not None and gid in gb:
                o = sg.obj(node_of[gid])
                o.position = list(ge[gid]["pose"][:3])
                o.room = _room_for(sg, o.xy, rooms_poly)
            elif gid in ge and gid not in gb:                     # appeared after the graph was built
                node_of[gid] = _new_node(sg, ge[gid], rooms_poly)
            elif gid not in ge and node_of[gid] is not None:       # vanished
                sg.objects = [o for o in sg.objects if o.id != node_of[gid]]
                node_of[gid] = None
    return sg, node_of.get(task.target_id)


def replay(ep: dict, oracles: set, env: dict) -> dict:
    task = episode_task(ep, env, oracles)
    sg, tgt = oracle_graph(ep, env, oracles, task)
    cfg = NavConfig(**{k: v for k, v in ep["config"].items() if k in NavConfig.__dataclass_fields__})
    if env.get("nav_model"):          # replay with another navigator than the logged one (see run.replay_models)
        cfg.llm_model = env["nav_model"]
    extra = [Chunk(c["id"], c["kind"], c["text"]) for c in ep.get("extra_chunks", [])]
    obj_chunks, room_chunks = serialize(sg, cfg)
    retrieved = retrieve(task.instruction, obj_chunks + extra, cfg.k, env["emb"], ep.get("embed_noise", 0.0),
                         np.random.default_rng(cfg.seed))
    if "retrieval_failure" in oracles and tgt and tgt not in [c.id for c, _ in retrieved]:
        tchunk = next(c for c in obj_chunks if c.id == tgt)
        retrieved = retrieved[:-1] + [(tchunk, retrieved[-1][1] if retrieved else 0.0)] if retrieved else [(tchunk, 0.0)]
    choosable = [c.id for c, _ in retrieved if c.kind == "object"]
    chosen = None
    if "llm_reasoning" in oracles:
        fit = set(dsg_matches(task.qualifiers, sg))
        chosen = next((c.id for c, _ in retrieved if c.id in fit), None)
    if chosen is None and choosable:
        msgs = build_prompt(task.instruction, room_chunks, retrieved,
                            None if "llm_reasoning" in oracles else ep.get("prompt_hint"))
        temp = 0.0 if "llm_reasoning" in oracles else cfg.temperature
        out = llm.chat_json(cfg.llm_model, msgs, schema(choosable), seed=cfg.seed, temperature=temp)
        chosen = (out["parsed"] or {}).get("target")
    node = next((o for o in sg.objects if o.id == chosen), None)
    dist = math.dist(node.xy, task.goal) if node else math.inf
    return dict(success=bool(dist <= task.success_radius), chosen_id=chosen,
                distance=round(dist, 3) if math.isfinite(dist) else None,
                chosen_position=list(node.xy) if node else None)


def single_stage(ep, env) -> dict:
    """P(e) = 1 if the oracle for e alone fixes the failure. Also returns the all-oracles outcome."""
    out = {e: float(replay(ep, {e}, env)["success"]) for e in ERROR_TYPES}
    out["_all"] = float(replay(ep, set(ERROR_TYPES), env)["success"])
    out["_none"] = float(replay(ep, set(), env)["success"])
    return out


def shapley(ep, env, cache: dict | None = None) -> dict:
    """Exact Shapley values of the 7 stages for v(S) = success with oracle set S (128 replays)."""
    v = {}
    for r in range(len(ERROR_TYPES) + 1):
        for S in itertools.combinations(ERROR_TYPES, r):
            v[frozenset(S)] = float(replay(ep, set(S), env)["success"])
    n = len(ERROR_TYPES)
    phi = {}
    for e in ERROR_TYPES:
        tot = 0.0
        for S, val in v.items():
            if e in S:
                continue
            w = math.factorial(len(S)) * math.factorial(n - len(S) - 1) / math.factorial(n)
            tot += w * (v[S | {e}] - val)
        phi[e] = tot
    phi["_v_all"], phi["_v_none"] = v[frozenset(ERROR_TYPES)], v[frozenset()]
    return phi
