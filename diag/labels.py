"""Ground-truth error labels for an episode ("how to confirm it happened" checks).

Every check uses ground truth and is applied to every episode, injected or not, so natural errors get
labelled by the same rule as injected ones. Attribution is evaluated on failed episodes, whose label
set is the set of checks that fire.

Definitions (target = the intended GT object; node = its matched DSG node in the clean graph of the
build scene; q = the instruction's qualifiers; DSG-match(q) = nodes the *graph* says satisfy q):

stale_graph          graph built in another scene, and the target or a reference object moved by more
                     than the success radius / appeared / disappeared between the two scenes
missed_detection     the target exists in the build scene but has no DSG node (never detected, or removed),
                     or the instruction uses a reference and none of the reference objects has a node
misclassification    the target's node (or a reference's node) carries a class different from the truth
room_segmentation    the instruction names a room, and the target's node is under a room with a different
                     name than its true room, or another node of the target class is under a room with the
                     instruction's room name although it is truly elsewhere
ambiguous_instruction more than one GT object in the current scene satisfies the instruction
retrieval_failure    the target's node is in the graph given to the navigator, the graph describes it in a
                     way that satisfies the instruction (node in DSG-match(q)), and it is not in the top-k
llm_reasoning        the episode failed, the target's node was retrieved and is in DSG-match(q), and the
                     LLM chose a node that is not in DSG-match(q) (the graph itself ruled the choice out)

The two downstream stages (retrieval, LLM) are only blamed when their input was sufficient, i.e. the
graph actually supports the target. Example: a chair relabelled "table" is (correctly) not retrieved
for "go to the chair"; that is a misclassification, not a retrieval failure. This matches the
counterfactual view: replacing retrieval by an oracle would not have saved that episode.
The graph-level checks are plain facts about the graph/instruction and may co-occur freely.
"""
from __future__ import annotations

import math

from diag.dsg import SceneGraph, match_to_gt
from diag.tasks import REL_RADIUS, ROOM_TEXT, Task

ERROR_TYPES = ("stale_graph", "missed_detection", "misclassification", "room_segmentation",
               "ambiguous_instruction", "retrieval_failure", "llm_reasoning")


def dsg_matches(q: dict, sg: SceneGraph) -> list[str]:
    out = []
    for o in sg.objects:
        if o.cls != q["cls"]:
            continue
        if q.get("room") and sg.room_name(o.room) != ROOM_TEXT[q["room"]]:
            continue
        if q.get("ref") and not any(p.cls == q["ref"] and p.id != o.id and math.dist(p.xy, o.xy) <= REL_RADIUS
                                    for p in sg.objects):
            continue
        out.append(o.id)
    return out


def _by_id(gt):
    return {o["id"]: o for o in gt["objects"]}


def target_node(task: Task, gt_build: dict, sg_clean: SceneGraph, sg_used: SceneGraph) -> str | None:
    """The target's DSG node in the graph the navigator sees (None if undetected/removed/absent)."""
    node = match_to_gt(sg_clean, gt_build["objects"]).get(task.target_id)
    return node if node in {o.id for o in sg_used.objects} else None


def label_episode(ep: dict, task: Task, gt_eval: dict, gt_build: dict, sg_clean: SceneGraph,
                  sg_used: SceneGraph) -> tuple[dict, dict]:
    """Returns (labels {type: bool}, evidence {...}). `sg_clean` is the unperturbed graph of the build
    scene (node ids are stable under perturbation); `sg_used` is what the navigator actually saw."""
    L, E = graph_labels(task, gt_eval, gt_build, sg_clean, sg_used)
    node_used, q = E["target_node_used"], task.qualifiers
    retrieved = [r["id"] for r in ep["retrieved"]]

    dm = dsg_matches(q, sg_used)
    E["dsg_matches"] = dm
    supported = node_used is not None and node_used in dm   # the graph's description fits the instruction
    E["graph_supports_target"] = supported

    # retrieval
    L["retrieval_failure"] = supported and node_used not in retrieved
    E["target_rank"] = retrieved.index(node_used) if node_used in retrieved else None

    # LLM reasoning
    L["llm_reasoning"] = not ep["success"] and supported and node_used in retrieved and ep["chosen_id"] not in dm
    return L, E


def graph_labels(task: Task, gt_eval: dict, gt_build: dict, sg_clean: SceneGraph,
                 sg_used: SceneGraph) -> tuple[dict, dict]:
    """The checks that depend only on the task and the graph (not on retrieval or the LLM), so an
    injection can be verified before the episode is run. retrieval_failure / llm_reasoning stay False."""
    q, radius = task.qualifiers, task.success_radius
    ev_objs, bd_objs = _by_id(gt_eval), _by_id(gt_build)
    match = match_to_gt(sg_clean, gt_build["objects"])
    used_ids = {o.id for o in sg_used.objects}
    node = match.get(task.target_id)                      # None if undetected or absent from build scene
    node_used = node if node in used_ids else None
    refs = list(task.ref_ids)
    ref_nodes = [match.get(r) for r in refs if match.get(r) in used_ids]
    L = dict.fromkeys(ERROR_TYPES, False)
    E = dict(target_node=node, target_node_used=node_used, target_node_in_graph=node_used is not None,
             ref_nodes=ref_nodes)

    # stale graph
    if sg_clean.scene != task.scene:
        changed = []
        for oid in [task.target_id] + refs:
            a, b = bd_objs.get(oid), ev_objs.get(oid)
            if (a is None) != (b is None) or (a and b and math.dist(a["pose"][:2], b["pose"][:2]) > radius):
                changed.append(oid)
        L["stale_graph"] = bool(changed)
        E["stale_changed"] = changed

    # missed detection (target present when the graph was built, but no node for it)
    target_in_build = task.target_id in bd_objs
    L["missed_detection"] = target_in_build and node_used is None
    if q.get("ref") and refs and not ref_nodes:
        L["missed_detection"] = True
        E["missed_reference"] = True

    # misclassification
    bad = []
    if node_used:
        if sg_used.obj(node_used).cls != bd_objs[task.target_id]["cls"]:
            bad.append(task.target_id)
    for r in refs:
        n = match.get(r)
        if n in used_ids and r in bd_objs and sg_used.obj(n).cls != bd_objs[r]["cls"]:
            bad.append(r)
    L["misclassification"] = bool(bad)
    E["misclassified"] = bad

    # room segmentation (only matters if the instruction names a room)
    if q.get("room"):
        want = ROOM_TEXT[q["room"]]
        wrong_target = bool(node_used and target_in_build and
                            sg_used.room_name(sg_used.obj(node_used).room) != ROOM_TEXT[bd_objs[task.target_id]["room"]])
        inv = {n: g for g, n in match.items() if n}
        false_members = [o.id for o in sg_used.objects if o.cls == q["cls"] and sg_used.room_name(o.room) == want
                         and o.id in inv and bd_objs[inv[o.id]]["room"] != q["room"]]
        L["room_segmentation"] = wrong_target or bool(false_members)
        E.update(room_target_wrong=wrong_target, room_false_members=false_members,
                 target_dsg_room=sg_used.room_name(sg_used.obj(node_used).room) if node_used else None)

    # ambiguity
    L["ambiguous_instruction"] = len(task.target_ids) > 1
    E["n_true_matches"] = len(task.target_ids)
    return L, E
