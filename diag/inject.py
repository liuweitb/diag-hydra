"""Error injection: each error type is injectable on its own, composable, and checked.

An episode is planned with a set of error types. `plan_episode` picks a task (and, for a stale graph,
a different build scene), then applies the injectors in a fixed order:

    ambiguous_instruction -> missed_detection -> misclassification -> room_segmentation
    -> retrieval_failure -> llm_reasoning            (stale_graph is chosen with the task)

Graph-level injections are *verified* with the same checks that produce the ground-truth labels
(`labels.graph_labels`); retrieval injections by recomputing the target's retrieval rank. If an
injection does not take, the plan is rejected and another task is drawn. llm_reasoning (confusing
prompt) can only be verified after the LLM runs; it is labelled post hoc like any natural error.

Graph perturbations keep object ids stable, so ground truth matched on the clean graph stays valid.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from diag import tasks as T
from diag.dsg import SceneGraph, match_to_gt, name_room
from diag.labels import ERROR_TYPES, dsg_matches, graph_labels
from diag.nav import Chunk, NavConfig, retrieve, serialize
from diag.paths import LABEL_NAMES, OBJECT_LABELS
from diag.tasks import ROOM_TEXT, Task, cls_text, drop_qualifier

GRAPH_TYPES = ("stale_graph", "missed_detection", "misclassification", "room_segmentation", "ambiguous_instruction")

# Planned categories for the dataset: clean, every single error, and compatible 2-3 error combinations.
# Excluded on purpose (cannot co-occur by definition, see labels.py): retrieval_failure and
# llm_reasoning are only blamed when the graph supports the target, so they cannot be combined with a
# missed/misclassified target or reference, or with the target in a wrong room; llm_reasoning also
# needs the target retrieved, so it excludes retrieval_failure.
CATEGORIES = [()] + [(e,) for e in ERROR_TYPES] + [
    ("stale_graph", "missed_detection"), ("stale_graph", "room_segmentation"),
    ("stale_graph", "ambiguous_instruction"), ("stale_graph", "retrieval_failure"),
    ("missed_detection", "room_segmentation"), ("missed_detection", "ambiguous_instruction"),
    ("misclassification", "room_segmentation"), ("misclassification", "ambiguous_instruction"),
    ("stale_graph", "misclassification"), ("room_segmentation", "ambiguous_instruction"),
    ("room_segmentation", "retrieval_failure"), ("ambiguous_instruction", "retrieval_failure"),
    ("ambiguous_instruction", "llm_reasoning"),
    ("stale_graph", "missed_detection", "ambiguous_instruction"),
    ("stale_graph", "room_segmentation", "retrieval_failure"),
    ("misclassification", "room_segmentation", "ambiguous_instruction"),
    ("missed_detection", "room_segmentation", "ambiguous_instruction"),
    ("room_segmentation", "ambiguous_instruction", "retrieval_failure"),
]

CONFUSING_HINTS = {
    "ref": "Hint: in this home, people name the object the robot should stop at *after* the word "
           "'next to', 'near' or 'beside'. Choose that object.",
    "room": "Hint: the room names in this scene graph are known to be unreliable. Prefer an object that is "
            "NOT in the room named in the instruction.",
    "any": "Hint: the instruction was written for a different home. Prefer the candidate that matches it least.",
}


@dataclasses.dataclass
class Ctx:
    task: Task
    gt_eval: dict
    gt_build: dict
    sg_clean: SceneGraph          # build-scene graph, unperturbed (ground-truth matching is done here)
    sg: SceneGraph                # graph the navigator will see
    k: int
    extra_chunks: list = dataclasses.field(default_factory=list)
    embed_noise: float = 0.0
    hint: str | None = None
    temperature: float = 0.0
    llm_seed: int = 0
    ops: list = dataclasses.field(default_factory=list)

    def match(self):
        return match_to_gt(self.sg_clean, self.gt_build["objects"])

    def node(self, gt_id):
        n = self.match().get(gt_id)
        return n if n in {o.id for o in self.sg.objects} else None

    def ref_nodes(self):
        return [n for r in self.task.ref_ids if (n := self.node(r))]


# --- graph operations (robot-side edits; ids stay stable) ----------------------------------------
def remove_node(sg: SceneGraph, oid: str):
    sg.objects = [o for o in sg.objects if o.id != oid]


def relabel_node(sg: SceneGraph, oid: str, label: int):
    sg.obj(oid).label = label


def reassign_room(sg: SceneGraph, oid: str, rid: str):
    sg.obj(oid).room = rid


def merge_rooms(sg: SceneGraph, keep: str, gone: str):
    for o in sg.objects:
        if o.room == gone:
            o.room = keep
    sg.rooms = [r for r in sg.rooms if r.id != gone]
    sg.room(keep).name = name_room([o.cls for o in sg.objects if o.room == keep])


# --- injectors: return False if not applicable to this context --------------------------------
def inj_ambiguous(ctx: Ctx, rng, planned, env) -> bool:
    t = drop_qualifier(ctx.task, ctx.gt_eval, rng)
    if t is None:
        return False
    ctx.ops.append(dict(type="ambiguous_instruction", op="drop_qualifier", before=ctx.task.instruction,
                        after=t.instruction, n_matches=len(t.target_ids)))
    ctx.task = t
    return True


def inj_missed(ctx: Ctx, rng, planned, env) -> bool:
    opts = []
    tgt = ctx.node(ctx.task.target_id)
    # retrieval failure needs the target in the graph: then only a reference may go missing
    if tgt and "retrieval_failure" not in planned:
        opts.append(("target", [tgt]))
    if ctx.task.qualifiers.get("ref") and ctx.ref_nodes():
        opts.append(("reference", ctx.ref_nodes()))
    if not opts:
        return False
    what, nodes = opts[rng.integers(len(opts))]
    for n in nodes:
        remove_node(ctx.sg, n)
    ctx.ops.append(dict(type="missed_detection", op="remove_node", what=what, nodes=nodes))
    return True


def inj_misclass(ctx: Ctx, rng, planned, env) -> bool:
    opts = []
    if (tgt := ctx.node(ctx.task.target_id)):
        opts.append(("target", tgt, ctx.task.qualifiers["cls"]))
    if ctx.task.qualifiers.get("ref") and ctx.ref_nodes():
        opts.append(("reference", ctx.ref_nodes()[rng.integers(len(ctx.ref_nodes()))], ctx.task.qualifiers["ref"]))
    if not opts:
        return False
    what, node, true_cls = opts[rng.integers(len(opts))]
    present = sorted({o.label for o in ctx.sg.objects})
    cands = [l for l in present if LABEL_NAMES[l] != true_cls and LABEL_NAMES[l] != ctx.task.qualifiers["cls"]]
    cands = cands or [l for l in sorted(OBJECT_LABELS) if LABEL_NAMES[l] != true_cls]
    new = int(cands[rng.integers(len(cands))])
    ctx.ops.append(dict(type="misclassification", op="relabel", what=what, node=node,
                        before=ctx.sg.obj(node).cls, after=LABEL_NAMES[new]))
    relabel_node(ctx.sg, node, new)
    return True


def inj_room(ctx: Ctx, rng, planned, env) -> bool:
    q = ctx.task.qualifiers
    if not q.get("room") or ctx.sg.room_mode != "oracle":
        return False
    want = ROOM_TEXT[q["room"]]
    for op in rng.permutation(["reassign", "merge", "false_member"]):
        trial = ctx.sg.copy()
        tgt = ctx.node(ctx.task.target_id)
        rec = dict(type="room_segmentation", op=str(op))
        if op == "reassign":
            if not tgt:
                continue
            others = [r.id for r in trial.rooms if r.id != trial.obj(tgt).room]
            rec.update(node=tgt, to=others[rng.integers(len(others))])
            reassign_room(trial, tgt, rec["to"])
        elif op == "merge":
            here = trial.obj(tgt).room if tgt else next((r.id for r in trial.rooms if r.name == want), None)
            others = [r.id for r in trial.rooms if r.id != here]
            if here is None or not others:
                continue
            other = others[rng.integers(len(others))]
            keep, gone = (other, here) if rng.random() < 0.5 else (here, other)
            merge_rooms(trial, keep, gone)
            rec.update(keep=keep, gone=gone, name=trial.room(keep).name)
        else:
            room_ids = [r.id for r in trial.rooms if r.name == want]
            cands = [o.id for o in trial.objects if o.cls == q["cls"] and o.id != tgt and o.room not in room_ids]
            if not room_ids or not cands:
                continue
            rec.update(node=cands[rng.integers(len(cands))], to=room_ids[0])
            reassign_room(trial, rec["node"], rec["to"])
        L, _ = graph_labels(ctx.task, ctx.gt_eval, ctx.gt_build, ctx.sg_clean, trial)
        if L["room_segmentation"]:
            ctx.sg = trial
            ctx.ops.append(rec)
            return True
    return False


def distractor_chunks(task: Task, sg: SceneGraph, rng, n: int) -> list[Chunk]:
    """Index entries that look like the instruction's target but have no node (e.g. left over from an
    old map). They compete for top-k slots but cannot be chosen."""
    q = task.qualifiers
    rooms = [r.name for r in sg.rooms] or ["room"]
    out = []
    for i in range(n):
        room = ROOM_TEXT.get(q["room"], rooms[0]) if q.get("room") and rng.random() < 0.7 else rooms[rng.integers(len(rooms))]
        near = f"{cls_text(q['ref'])} D{n + i} ({rng.uniform(0.3, 1.4):.1f} m)" if q.get("ref") else \
            f"{cls_text(sg.objects[rng.integers(len(sg.objects))].cls)} D{n + i} ({rng.uniform(0.5, 2):.1f} m)"
        x, y = rng.uniform(-9, 9), rng.uniform(-5, 5)
        out.append(Chunk(f"D{i}", "distractor",
                         f"D{i}: {cls_text(q['cls'])} at ({x:.1f}, {y:.1f}) in the {room}. Near: {near}."))
    return out


def target_rank(ctx: Ctx, env) -> int | None:
    tgt = ctx.node(ctx.task.target_id)
    if tgt is None:
        return None
    obj_chunks, _ = serialize(ctx.sg, env["cfg"])
    pool = obj_chunks + ctx.extra_chunks
    ranked = retrieve(ctx.task.instruction, pool, len(pool), env["emb"], ctx.embed_noise,
                      np.random.default_rng(env["cfg"].seed))
    return next(i for i, (c, _) in enumerate(ranked) if c.id == tgt)


def inj_retrieval(ctx: Ctx, rng, planned, env) -> bool:
    tgt = ctx.node(ctx.task.target_id)
    # retrieval is only to blame if the graph's description of the target fits the instruction
    if tgt is None or tgt not in dsg_matches(ctx.task.qualifiers, ctx.sg):
        return False
    for method in rng.permutation(["lower_k", "distractors", "embed_noise"]):
        save = (ctx.k, list(ctx.extra_chunks), ctx.embed_noise)
        if method == "lower_k":
            r = target_rank(ctx, env)
            if r is None or r < 1:
                continue
            ctx.k = int(rng.integers(1, min(r, ctx.k) + 1)) if r >= 1 else ctx.k
            rec = dict(k=ctx.k, rank=r)
        elif method == "distractors":
            ctx.extra_chunks = ctx.extra_chunks + distractor_chunks(ctx.task, ctx.sg, rng, int(rng.integers(6, 13)))
            rec = dict(n=len(ctx.extra_chunks))
        else:
            for sigma in (0.03, 0.05, 0.08, 0.12):
                ctx.embed_noise = sigma
                if (target_rank(ctx, env) or 0) >= ctx.k:
                    break
            rec = dict(sigma=ctx.embed_noise)
        r = target_rank(ctx, env)
        if r is not None and r >= ctx.k:
            ctx.ops.append(dict(type="retrieval_failure", op=str(method), rank_after=r, **rec))
            return True
        ctx.k, ctx.extra_chunks, ctx.embed_noise = save
    return False


LLM_TEMPERATURE = 1.5


def inj_llm(ctx: Ctx, rng, planned, env) -> bool:
    """Degraded reasoning: a misleading hint + sampled decoding (T = 1.5) on the same navigator model.
    Measured on 30 clean tasks with llama3.2:3b: greedy 0/30 LLM failures, hint alone <= 2/30,
    T = 1.5 alone 4/30, hint + T = 1.5 6/30. It only *sometimes* induces a failure, so the dataset
    builder keeps an llm_reasoning-planned episode only if the post-hoc check fires."""
    q = ctx.task.qualifiers
    keys = [k for k in ("ref", "room") if q.get(k)] or ["any"]
    key = keys[rng.integers(len(keys))]
    ctx.hint = CONFUSING_HINTS[key]
    ctx.temperature = LLM_TEMPERATURE
    ctx.llm_seed = int(rng.integers(1 << 30))
    ctx.ops.append(dict(type="llm_reasoning", op="confusing_prompt+sampling", hint=key,
                        temperature=LLM_TEMPERATURE, seed=ctx.llm_seed))
    return True


def apply_ops(sg_clean: SceneGraph, ops: list[dict], skip: set[str] = frozenset()) -> SceneGraph:
    """Re-apply the recorded graph edits of an episode to its clean build graph, leaving out the
    error types in `skip`. With skip=set() this reproduces the graph the navigator saw; skipping a
    type is the graph-side oracle for that type (used by counterfactual replay)."""
    sg = sg_clean.copy()
    name_to_label = {v: k for k, v in LABEL_NAMES.items()}
    for op in ops:
        if op["type"] in skip:
            continue
        if op["type"] == "missed_detection":
            for n in op["nodes"]:
                remove_node(sg, n)
        elif op["type"] == "misclassification":
            relabel_node(sg, op["node"], name_to_label[op["after"]])
        elif op["type"] == "room_segmentation":
            if op["op"] == "merge":
                merge_rooms(sg, op["keep"], op["gone"])
            else:
                reassign_room(sg, op["node"], op["to"])
    return sg


INJECTORS = [("ambiguous_instruction", inj_ambiguous), ("missed_detection", inj_missed),
             ("misclassification", inj_misclass), ("room_segmentation", inj_room),
             ("retrieval_failure", inj_retrieval), ("llm_reasoning", inj_llm)]


def stale_candidates(scenes: list[str], gts: dict, tasks: dict) -> list[tuple[Task, str]]:
    """(task in scene B, build scene A != B) where the target or a reference changed between A and B."""
    out = []
    for b in scenes:
        for a in scenes:
            if a == b:
                continue
            ga, gb = ({o["id"]: o for o in gts[s]["objects"]} for s in (a, b))
            for t in tasks[b]:
                for oid in [t.target_id] + t.ref_ids:
                    x, y = ga.get(oid), gb.get(oid)
                    if (x is None) != (y is None) or (x and y and math.dist(x["pose"][:2], y["pose"][:2]) > t.success_radius):
                        out.append((t, a))
                        break
    return out


def plan_episode(planned: tuple, rng, env) -> Ctx | None:
    """Draw a task (+ build scene and room mode) and apply the planned injections. None = rejected."""
    planned = set(planned)
    if "stale_graph" in planned:
        if not env["stale"]:
            return None
        task, build = env["stale"][rng.integers(len(env["stale"]))]
    else:
        scene = env["scenes"][rng.integers(len(env["scenes"]))]
        task, build = env["tasks"][scene][rng.integers(len(env["tasks"][scene]))], scene
    mode = "oracle" if "room_segmentation" in planned else ("hydra" if rng.random() < 0.5 else "oracle")
    sg_clean = env["graphs"][(build, mode)]
    ctx = Ctx(task=task, gt_eval=env["gts"][task.scene], gt_build=env["gts"][build], sg_clean=sg_clean,
              sg=sg_clean.copy(), k=env["cfg"].k)
    if "stale_graph" in planned:
        ctx.ops.append(dict(type="stale_graph", op="graph_from_other_scene", build_scene=build, scene=task.scene))
    for etype, fn in INJECTORS:
        if etype in planned and not fn(ctx, rng, planned, env):
            return None
    L, _ = graph_labels(ctx.task, ctx.gt_eval, ctx.gt_build, ctx.sg_clean, ctx.sg)
    if not all(L[e] for e in planned if e in GRAPH_TYPES):
        return None
    ctx.task = dataclasses.replace(ctx.task, injected_errors=sorted(planned))
    return ctx
