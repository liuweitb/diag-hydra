"""Every injector must (a) apply on its own, (b) compose, and (c) make its ground-truth check fire."""
import hashlib
import json

import numpy as np
import pytest

from diag import inject as I
from diag.dsg import load_dsg
from diag.labels import graph_labels
from diag.nav import NavConfig
from diag.tasks import generate_tasks
from test_nav import gt_obj, write_dsg


class BagOfWords:
    """Deterministic stand-in for the Ollama embedder."""

    def embed(self, texts):
        out = np.zeros((len(texts), 256), np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().replace(".", " ").replace(",", " ").split():
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
        return out / np.linalg.norm(out, axis=1, keepdims=True)


@pytest.fixture
def world(tmp_path):
    objs = [gt_obj("Bed", "bed", -6, 2, "bedroom"), gt_obj("ChairB", "chair", -8, 2, "bedroom"),
            gt_obj("Sofa", "sofa", 0, -2, "living_room"), gt_obj("Tbl", "table", 1.0, -2, "living_room"),
            gt_obj("ChairL", "chair", 1.5, -1.2, "living_room"), gt_obj("TV", "tv", 1, -5, "living_room"),
            gt_obj("ChairG", "chair", 0, 4, "gym"), gt_obj("Fit", "fitness_equipment", 3, 3, "gym")]
    objs += [gt_obj(f"Chair{i}", "chair", -9 + i * 1.2, -4, "bedroom") for i in range(6)]   # retrieval clutter
    gt0 = dict(variant="s0", objects=objs, removed=[], changes=[], rooms=[])
    gt1 = json.loads(json.dumps(gt0))
    gt1["variant"] = "s1"
    next(o for o in gt1["objects"] if o["id"] == "ChairL")["pose"][:2] = [3.0, 4.5]      # moved to the gym
    next(o for o in gt1["objects"] if o["id"] == "ChairL").update(room="gym")
    gts = {"s0": gt0, "s1": gt1}
    rooms = {o["id"]: o["room"] for o in objs}
    graphs = {}
    for s in gts:
        d = tmp_path / s
        d.mkdir()
        for mode in ("hydra", "oracle"):
            graphs[(s, mode)] = load_dsg(write_dsg(d, gts[s], rooms), s, mode)
    tasks = {s: generate_tasks(gts[s], 0) for s in gts}
    env = dict(scenes=["s0", "s1"], gts=gts, tasks=tasks, graphs=graphs, cfg=NavConfig(k=4),
               emb=BagOfWords(), stale=I.stale_candidates(["s0", "s1"], gts, tasks))
    return env


def ctx_for(env, task, build=None, mode="oracle"):
    sg = env["graphs"][(build or task.scene, mode)]
    return I.Ctx(task=task, gt_eval=env["gts"][task.scene], gt_build=env["gts"][build or task.scene],
                 sg_clean=sg, sg=sg.copy(), k=env["cfg"].k)


def task(env, target, form, scene="s0"):
    return next(t for t in env["tasks"][scene] if t.target_id == target and t.form == form)


def labels(ctx):
    return graph_labels(ctx.task, ctx.gt_eval, ctx.gt_build, ctx.sg_clean, ctx.sg)[0]


def test_clean_context_has_no_graph_errors(world):
    for t in world["tasks"]["s0"]:
        assert not any(labels(ctx_for(world, t)).values()), t.instruction


@pytest.mark.parametrize("etype, fn", [("missed_detection", I.inj_missed), ("misclassification", I.inj_misclass),
                                       ("room_segmentation", I.inj_room), ("ambiguous_instruction", I.inj_ambiguous)])
def test_single_graph_injection_fires_its_check(world, etype, fn):
    t = task(world, "ChairL", "cls_room")
    fired = 0
    for seed in range(10):
        ctx = ctx_for(world, t)
        if fn(ctx, np.random.default_rng(seed), {etype}, world):
            L = labels(ctx)
            assert L[etype], (seed, ctx.ops)
            assert ctx.ops and ctx.ops[-1]["type"] == etype
            # the clean graph is never touched
            assert len(ctx.sg_clean.objects) == len(world["graphs"][("s0", "oracle")].objects)
            fired += 1
    assert fired == 10


def test_room_injection_only_for_room_instructions_in_oracle_mode(world):
    assert not I.inj_room(ctx_for(world, task(world, "Sofa", "cls")), np.random.default_rng(0), set(), world)
    assert not I.inj_room(ctx_for(world, task(world, "ChairL", "cls_room"), mode="hydra"),
                          np.random.default_rng(0), set(), world)


def test_retrieval_injection_pushes_target_out_of_topk(world):
    t = task(world, "ChairL", "cls_room")
    for seed in range(5):
        ctx = ctx_for(world, t)
        r0 = I.target_rank(ctx, world)
        assert I.inj_retrieval(ctx, np.random.default_rng(seed), {"retrieval_failure"}, world)
        assert I.target_rank(ctx, world) >= ctx.k, ctx.ops
        assert ctx.ops[-1]["op"] in ("lower_k", "distractors", "embed_noise")
        assert r0 is not None


def test_stale_candidates_and_plan(world):
    assert any(t.target_id == "ChairL" and t.scene == "s1" and a == "s0" for t, a in world["stale"])
    ctx = None
    for seed in range(20):
        ctx = I.plan_episode(("stale_graph",), np.random.default_rng(seed), world)
        if ctx:
            break
    assert ctx and ctx.sg.scene != ctx.task.scene and labels(ctx)["stale_graph"]


@pytest.mark.parametrize("cat", I.CATEGORIES)
def test_planned_categories_verify(world, cat):
    """Every category can be planned, and every accepted plan has its graph-level checks firing
    and one injection record per planned type."""
    got = 0
    for seed in range(60):
        ctx = I.plan_episode(cat, np.random.default_rng(seed), world)
        if ctx is None:
            continue
        L = labels(ctx)
        assert all(L[e] for e in cat if e in I.GRAPH_TYPES), (cat, ctx.ops)
        assert sorted({op["type"] for op in ctx.ops}) == sorted(cat)
        if "retrieval_failure" in cat:
            assert I.target_rank(ctx, world) >= ctx.k
        if "llm_reasoning" in cat:
            assert ctx.hint
        assert ctx.task.injected_errors == sorted(cat)
        got += 1
    assert got > 0, cat


def test_compose_missed_reference_with_retrieval(world):
    """With retrieval planned, missed_detection must remove a reference, never the target."""
    t = task(world, "ChairL", "cls_ref")
    for seed in range(10):
        ctx = ctx_for(world, t)
        if I.inj_missed(ctx, np.random.default_rng(seed), {"missed_detection", "retrieval_failure"}, world):
            assert ctx.ops[-1]["what"] == "reference"
            assert ctx.node(t.target_id) is not None


def test_apply_ops_reproduces_and_undoes_injections(world):
    from diag.labels import graph_labels
    for cat in [("missed_detection", "room_segmentation"), ("misclassification", "room_segmentation"),
                ("misclassification",), ("room_segmentation",)]:
        for seed in range(30):
            ctx = I.plan_episode(cat, np.random.default_rng(seed), world)
            if ctx is None:
                continue
            again = I.apply_ops(ctx.sg_clean, ctx.ops)
            key = lambda sg: ([(o.id, o.label, o.room) for o in sg.objects], [(r.id, r.name) for r in sg.rooms])
            assert key(again) == key(ctx.sg)
            for e in cat:                                    # removing one type's ops removes its label
                L, _ = graph_labels(ctx.task, ctx.gt_eval, ctx.gt_build, ctx.sg_clean, I.apply_ops(ctx.sg_clean, ctx.ops, {e}))
                assert not L[e], (cat, e, ctx.ops)
