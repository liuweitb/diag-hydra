"""Tasks, DSG loading, GT labels and log-prob parsing on a small synthetic scene (no Ollama needed)."""
import json
import math

import numpy as np
import pytest

from diag import llm
from diag.dsg import load_dsg, match_to_gt, name_room
from diag.labels import dsg_matches, label_episode
from diag.tasks import Task, drop_qualifier, generate_tasks, matches

L = {"bed": 6, "sofa": 7, "chair": 8, "table": 9, "tv": 12, "trashcan": 18, "fitness_equipment": 22}


def gt_obj(oid, cls, x, y, room):
    return dict(id=oid, cls=cls, label=L[cls], uri="", pose=[x, y, 0, 0, 0, 0], room=room, status="unchanged")


@pytest.fixture
def gt():
    objs = [gt_obj("Bed", "bed", -6, 2, "bedroom"), gt_obj("ChairB", "chair", -8, 2, "bedroom"),
            gt_obj("Sofa", "sofa", 0, -2, "living_room"), gt_obj("Tbl", "table", 1.0, -2, "living_room"),
            gt_obj("ChairL", "chair", 1.5, -1.2, "living_room"), gt_obj("TV", "tv", 1, -5, "living_room"),
            gt_obj("ChairG", "chair", 0, 4, "gym"), gt_obj("Fit", "fitness_equipment", 3, 3, "gym")]
    return dict(variant="s0", objects=objs, removed=[], changes=[], rooms=[])


def write_dsg(tmp_path, gt, rooms_of_objects, skip=()):
    """Hydra-like dsg.json: one place per object, places attached to Hydra rooms."""
    nodes, edges = [], []
    room_ids = sorted(set(rooms_of_objects.values()))
    for i, r in enumerate(room_ids):
        nodes.append(dict(id=1000 + i, layer=4, partition=0, attributes=dict(position=[i, 0, 1.5], semantic_label=0)))
    for i, o in enumerate(gt["objects"]):
        if o["id"] in skip:
            continue
        nodes.append(dict(id=10 + i, layer=2, partition=0, attributes=dict(
            semantic_label=o["label"], position=[o["pose"][0] + 0.1, o["pose"][1], 0.5],
            bounding_box=dict(dimensions=[1, 1, 1]), last_update_time_ns=int(1e9 * (100 + i)), mesh_connections=[0] * 50)))
        nodes.append(dict(id=500 + i, layer=3, partition=0, attributes=dict(position=o["pose"][:2] + [0.3])))
        edges.append(dict(source=500 + i, target=10 + i))
        edges.append(dict(source=1000 + room_ids.index(rooms_of_objects[o["id"]]), target=500 + i))
    p = tmp_path / "dsg.json"
    p.write_text(json.dumps(dict(nodes=nodes, edges=edges)))
    return p


def test_generated_tasks_are_unambiguous_and_relation_holds(gt):
    ts = generate_tasks(gt, seed=0)
    assert ts
    for t in ts:
        assert matches(t.qualifiers, gt["objects"]) == [t.target_id]
        assert t.target_ids == [t.target_id]
        if t.qualifiers["ref"]:
            tgt = next(o for o in gt["objects"] if o["id"] == t.target_id)
            assert all(math.dist(tgt["pose"][:2], next(o for o in gt["objects"] if o["id"] == r)["pose"][:2]) <= 1.5
                       for r in t.ref_ids) and t.ref_ids
    forms = {t.id.split(":")[-1] for t in ts if t.target_id == "ChairL"}
    assert "cls" not in forms                     # 3 chairs in the house
    assert {"cls_room", "cls_ref"} <= forms       # "chair in the living room", "chair next to the table"


def test_drop_qualifier_makes_instruction_ambiguous(gt):
    t = next(t for t in generate_tasks(gt, 0) if t.target_id == "ChairL" and t.form == "cls_room")
    a = drop_qualifier(t, gt, np.random.default_rng(0))
    assert a.qualifiers["room"] is None and len(a.target_ids) == 3 and a.target_id == "ChairL"
    assert "ambiguous_instruction" in a.injected_errors
    assert drop_qualifier(next(t for t in generate_tasks(gt, 0) if t.form == "cls"), gt, np.random.default_rng(0)) is None


def test_name_room():
    assert name_room(["bed", "chair"]) == "bedroom"
    assert name_room(["sofa", "tv", "fitness_equipment"]) == "living room"
    assert name_room(["chair"]) == "room"


def test_load_dsg_hydra_rooms_and_matching(tmp_path, gt):
    # Hydra merged living room + gym into one room: it is named from its content
    rooms = {o["id"]: ("A" if o["room"] == "bedroom" else "B") for o in gt["objects"]}
    sg = load_dsg(write_dsg(tmp_path, gt, rooms, skip={"TV"}), "s0", "hydra")
    assert [r.name for r in sg.rooms] == ["bedroom", "living room"]
    m = match_to_gt(sg, gt["objects"])
    assert m["TV"] is None and all(m[k] for k in ("Bed", "ChairL", "ChairG"))
    assert sg.room_name(sg.obj(m["ChairG"]).room) == "living room"     # truly in the gym
    assert sg.obj(m["Bed"]).support == 50 and sg.end_time_s > 100


def ep_for(sg, task, chosen, retrieved):
    node = sg.obj(chosen)
    d = math.dist(node.xy, task.goal)
    return dict(retrieved=[dict(id=r) for r in retrieved], chosen_id=chosen, success=d <= task.success_radius)


def task_for(gt, target, form):
    return next(t for t in generate_tasks(gt, 0) if t.target_id == target and t.form == form)


def test_labels_room_segmentation_and_llm(tmp_path, gt):
    rooms = {o["id"]: ("A" if o["room"] == "bedroom" else "B") for o in gt["objects"]}
    hydra = load_dsg(write_dsg(tmp_path, gt, rooms), "s0", "hydra")
    m = match_to_gt(hydra, gt["objects"])
    t = task_for(gt, "ChairG", "cls_room")                         # "chair in the gym"
    ep = ep_for(hydra, t, m["ChairL"], [m["ChairL"], m["ChairG"]])
    lab, ev = label_episode(ep, t, gt, gt, hydra, hydra)
    assert lab["room_segmentation"] and ev["room_target_wrong"]     # gym chair sits in "living room"
    assert not lab["llm_reasoning"]                                 # graph has no chair named "gym": not the LLM's fault
    assert not lab["retrieval_failure"] and not lab["missed_detection"]

    oracle = load_dsg(write_dsg(tmp_path, gt, rooms), "s0", "oracle")
    t2 = task_for(gt, "ChairL", "cls_room")                        # "chair in the living room"
    assert dsg_matches(t2.qualifiers, oracle) == [m["ChairL"]]
    lab, _ = label_episode(ep_for(oracle, t2, m["ChairB"], [m["ChairL"], m["ChairB"]]), t2, gt, gt, oracle, oracle)
    assert lab["llm_reasoning"] and sum(lab.values()) == 1
    lab, _ = label_episode(ep_for(oracle, t2, m["ChairL"], [m["ChairL"]]), t2, gt, gt, oracle, oracle)
    assert not any(lab.values())                                    # clean success


def test_labels_missed_retrieval_stale(tmp_path, gt):
    rooms = {o["id"]: o["room"] for o in gt["objects"]}
    sg = load_dsg(write_dsg(tmp_path, gt, rooms, skip={"ChairL"}), "s0", "oracle")
    m = match_to_gt(sg, gt["objects"])
    t = task_for(gt, "ChairL", "cls_room")
    lab, _ = label_episode(ep_for(sg, t, m["ChairB"], [m["ChairB"]]), t, gt, gt, sg, sg)
    assert lab["missed_detection"] and not lab["retrieval_failure"] and not lab["llm_reasoning"]

    sg = load_dsg(write_dsg(tmp_path, gt, rooms), "s0", "oracle")
    m = match_to_gt(sg, gt["objects"])
    t = task_for(gt, "Sofa", "cls")
    lab, _ = label_episode(ep_for(sg, t, m["Tbl"], [m["Tbl"]]), t, gt, gt, sg, sg)
    assert lab["retrieval_failure"] and not lab["llm_reasoning"]

    # graph built in s0, robot now in s1 where the sofa moved 4 m
    gt1 = json.loads(json.dumps(gt))
    gt1["variant"] = "s1"
    next(o for o in gt1["objects"] if o["id"] == "Sofa")["pose"][:2] = [4.0, -2.0]
    t = task_for(gt1, "Sofa", "cls")
    lab, ev = label_episode(ep_for(sg, t, m["Sofa"], [m["Sofa"]]), t, gt1, gt, sg, sg)
    assert lab["stale_graph"] and ev["stale_changed"] == ["Sofa"] and not lab["llm_reasoning"]


def test_value_logprob_spans_the_id_tokens():
    toks = [dict(token=t, logprob=lp, top_logprobs=[dict(token=t, logprob=lp), dict(token="9", logprob=-3.0)])
            for t, lp in [('{"', 0), ('reason', 0), ('":"', 0), ('x', -0.1), ('",', 0), ('"target', 0), ('":', 0),
                          (' "', 0), ('O', -0.01), ('1', -0.2), ('2', -0.3), ('",', 0), ('"confidence', 0)]]
    assert llm.value_token_span(toks, "target") == (8, 11)
    r = llm.value_logprob(toks, "target")
    assert r["logprob"] == pytest.approx(-0.51)
    assert r["min_token_prob"] == pytest.approx(math.exp(-0.3))
    assert r["alternatives"][1] == ("9", round(math.exp(-3.0), 4))


def test_borderline_relations_are_not_generated(gt):
    # a second living-room chair 1.8 m from the table: outside 1.5 m, but inside the 0.5 m safety margin
    gt["objects"].append(gt_obj("ChairX", "chair", 2.8, -2.0, "living_room"))
    ts = generate_tasks(gt, 0)
    assert not [t for t in ts if t.target_id == "ChairL" and t.form == "cls_ref"]
    assert matches(dict(cls="chair", room=None, ref="table"), gt["objects"]) == ["ChairL"]   # strictly unique


def test_downstream_stages_not_blamed_when_graph_does_not_support_target(tmp_path, gt):
    """A target relabelled in the graph is (correctly) not retrieved: misclassification only."""
    rooms = {o["id"]: o["room"] for o in gt["objects"]}
    clean = load_dsg(write_dsg(tmp_path, gt, rooms), "s0", "oracle")
    m = match_to_gt(clean, gt["objects"])
    used = clean.copy()
    used.obj(m["Sofa"]).label = L["table"]
    t = task_for(gt, "Sofa", "cls")
    ep = dict(retrieved=[dict(id=m["Tbl"])], chosen_id=m["Tbl"], success=False)
    lab, ev = label_episode(ep, t, gt, gt, clean, used)
    assert lab["misclassification"] and not lab["retrieval_failure"] and not lab["llm_reasoning"]
    assert ev["graph_supports_target"] is False


def test_openai_key_only_sent_to_openai(monkeypatch):
    from diag import llm
    for k in ("DIAG_LLM_BACKEND", "DIAG_LLM_BASE_URL", "DIAG_LLM_API_KEY", "DIAG_EMBED_BACKEND",
              "DIAG_EMBED_BASE_URL", "DIAG_EMBED_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    monkeypatch.setenv("DIAG_LLM_BACKEND", "openai")
    assert llm._endpoint("LLM") == ("openai", "https://api.openai.com/v1", "sk-secret")
    monkeypatch.setenv("DIAG_LLM_BASE_URL", "http://gpu-box:8000/v1/")
    assert llm._endpoint("LLM") == ("openai", "http://gpu-box:8000/v1", "")
    monkeypatch.setenv("DIAG_LLM_API_KEY", "server-token")
    assert llm._endpoint("LLM")[2] == "server-token"
    monkeypatch.setenv("DIAG_EMBED_BACKEND", "ollama")
    monkeypatch.setenv("DIAG_EMBED_BASE_URL", "localhost:11434")
    assert llm._endpoint("EMBED") == ("ollama", "http://localhost:11434", "")
