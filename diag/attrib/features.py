"""Test-time evidence for attribution. Uses ONLY what the robot has after a failed episode:

* the instruction (its parsed qualifiers: class, room, "next to" class)
* the scene graph it navigated with (node classes, positions, rooms, mesh support, last-seen times)
* retrieval scores and which index entries were retrieved (incl. entries with no graph node)
* the LLM's output (chosen node, verbalised confidence, token log-probs)
* the failure signal

Nothing here reads ground truth, labels, evidence, injection ops or the scene the robot is in.
(`episode_graph` replays the recorded graph edits only to *reconstruct* the graph the robot saw,
which it had at test time.)
"""
from __future__ import annotations

import math

import numpy as np

from diag.dsg import SceneGraph
from diag.inject import apply_ops
from diag.labels import dsg_matches
from diag.tasks import REL_RADIUS, ROOM_TEXT

FEATURES = [
    "has_room", "has_ref", "n_cls_nodes", "n_ref_nodes", "ref_absent", "room_name_in_graph",
    "n_cls_in_room", "n_matches", "n_match_no_room", "n_match_no_ref", "n_rooms", "largest_room_frac",
    "k", "top1_score", "topk_mean_score", "score_gap", "n_dangling_retrieved", "n_matches_retrieved",
    "n_matches_not_retrieved", "chosen_in_matches", "chosen_cls_ok", "chosen_room_ok", "chosen_ref_ok",
    "verbal_conf", "token_prob", "min_token_prob", "chosen_log_support", "chosen_age_frac",
    "cls_mean_log_support",
]

GRAPH_OP_TYPES = {"missed_detection", "misclassification", "room_segmentation"}


def episode_graph(ep: dict, graphs: dict) -> SceneGraph:
    """The graph the navigator used: clean graph of the build scene + the recorded graph edits."""
    return apply_ops(graphs[(ep["build_scene"], ep["room_mode"])], ep.get("injection_ops", []))


def _has_ref_near(sg, o, ref_cls):
    return any(p.cls == ref_cls and p.id != o.id and math.dist(p.xy, o.xy) <= REL_RADIUS for p in sg.objects)


def features(ep: dict, sg: SceneGraph) -> dict[str, float]:
    q = ep["qualifiers"]
    room_txt = ROOM_TEXT.get(q.get("room")) if q.get("room") else None
    cls_nodes = [o for o in sg.objects if o.cls == q["cls"]]
    ref_nodes = [o for o in sg.objects if q.get("ref") and o.cls == q["ref"]]
    matches = set(dsg_matches(q, sg))
    no_room = set(dsg_matches(dict(q, room=None), sg))
    no_ref = set(dsg_matches(dict(q, ref=None), sg))
    sizes = [sum(o.room == r.id for o in sg.objects) for r in sg.rooms] or [0]
    retrieved = ep["retrieved"]
    scores = [r["score"] for r in retrieved] or [0.0]
    node_ids = {o.id for o in sg.objects}
    ret_ids = [r["id"] for r in retrieved]
    chosen = next((o for o in sg.objects if o.id == ep.get("chosen_id")), None)
    f = dict(
        has_room=float(bool(q.get("room"))), has_ref=float(bool(q.get("ref"))),
        n_cls_nodes=math.log1p(len(cls_nodes)), n_ref_nodes=math.log1p(len(ref_nodes)),
        ref_absent=float(bool(q.get("ref")) and not ref_nodes),
        room_name_in_graph=float(room_txt in {r.name for r in sg.rooms}) if room_txt else 1.0,
        n_cls_in_room=math.log1p(sum(sg.room_name(o.room) == room_txt for o in cls_nodes)) if room_txt else math.log1p(len(cls_nodes)),
        n_matches=math.log1p(len(matches)), n_match_no_room=math.log1p(len(no_room)), n_match_no_ref=math.log1p(len(no_ref)),
        n_rooms=float(len(sg.rooms)), largest_room_frac=max(sizes) / max(len(sg.objects), 1),
        k=float(ep["config"]["k"]), top1_score=scores[0], topk_mean_score=float(np.mean(scores)),
        score_gap=scores[0] - scores[-1],
        n_dangling_retrieved=float(sum(i not in node_ids for i in ret_ids)),
        n_matches_retrieved=float(len(matches & set(ret_ids))),
        n_matches_not_retrieved=float(len(matches - set(ret_ids))),
        chosen_in_matches=float(chosen is not None and chosen.id in matches),
        chosen_cls_ok=float(chosen is not None and chosen.cls == q["cls"]),
        chosen_room_ok=float(chosen is not None and sg.room_name(chosen.room) == room_txt) if room_txt else 1.0,
        chosen_ref_ok=float(chosen is not None and _has_ref_near(sg, chosen, q["ref"])) if q.get("ref") else 1.0,
        verbal_conf=float(ep["verbal_confidence"]) if isinstance(ep.get("verbal_confidence"), (int, float)) else 0.5,
        token_prob=float(ep["target_token_prob"]) if ep.get("target_token_prob") is not None else 0.5,
        min_token_prob=float(ep["target_min_token_prob"]) if ep.get("target_min_token_prob") is not None else 0.5,
        chosen_log_support=math.log1p(chosen.support) if chosen else 0.0,
        chosen_age_frac=(sg.end_time_s - chosen.last_seen_s) / max(sg.end_time_s, 1.0) if chosen else 1.0,
        cls_mean_log_support=float(np.mean([math.log1p(o.support) for o in cls_nodes])) if cls_nodes else 0.0,
    )
    assert list(f) == FEATURES
    return f


def feature_matrix(eps: list[dict], graphs: dict) -> np.ndarray:
    return np.array([[features(e, episode_graph(e, graphs))[k] for k in FEATURES] for e in eps], float)


def describe(f: dict[str, float]) -> str:
    """The evidence features as short text lines (used by the evidence-augmented LLM attributor)."""
    lines = []
    n = lambda k: int(round(math.expm1(f[k])))
    lines.append(f"- graph nodes of the instruction's class: {n('n_cls_nodes')}")
    if f["has_ref"]:
        lines.append(f"- graph nodes of the reference class: {n('n_ref_nodes')}")
    if f["has_room"]:
        lines.append(f"- the room named in the instruction exists in the graph: {'yes' if f['room_name_in_graph'] else 'NO'}")
        lines.append(f"- nodes of the class in that room: {n('n_cls_in_room')}")
    lines.append(f"- nodes matching the whole instruction: {n('n_matches')}"
                 + (f" (ignoring the room: {n('n_match_no_room')})" if f["has_room"] else "")
                 + (f" (ignoring 'next to': {n('n_match_no_ref')})" if f["has_ref"] else ""))
    lines.append(f"- rooms in the graph: {int(f['n_rooms'])}; largest room holds {f['largest_room_frac']:.0%} of objects")
    lines.append(f"- retrieval: k={int(f['k'])}, top score {f['top1_score']:.2f}, mean {f['topk_mean_score']:.2f}, "
                 f"{int(f['n_dangling_retrieved'])} retrieved entries have no graph node")
    lines.append(f"- matching nodes retrieved: {int(f['n_matches_retrieved'])}, matching nodes NOT retrieved: "
                 f"{int(f['n_matches_not_retrieved'])}")
    lines.append(f"- chosen node matches the instruction: {'yes' if f['chosen_in_matches'] else 'NO'} (class "
                 f"{'ok' if f['chosen_cls_ok'] else 'WRONG'}"
                 + (f", room {'ok' if f['chosen_room_ok'] else 'WRONG'}" if f["has_room"] else "")
                 + (f", next-to {'ok' if f['chosen_ref_ok'] else 'WRONG'}" if f["has_ref"] else "") + ")")
    lines.append(f"- navigator confidence: stated {f['verbal_conf']:.2f}, token probability {f['token_prob']:.2f}")
    return "\n".join(lines)
