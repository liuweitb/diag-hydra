import math

import pytest

from diag.paths import BASE_WORLD
from diag.scenes import sdf
from diag.scenes import variant as V
from diag.scenes.rooms import load_rooms


@pytest.fixture(scope="module")
def base():
    return BASE_WORLD.read_text()


@pytest.fixture(scope="module")
def rooms():
    return load_rooms()


@pytest.fixture(scope="module")
def fs():
    return V.FreeSpace()


def objs(text):
    return {m.name: m for m in sdf.parse_models(text) if m.is_object}


def spec(*ops, vid="vtest"):
    return dict(id=vid, description="", ops=list(ops))


def test_parse_base_skips_comments_and_finds_all_poses(base):
    o = objs(base)
    assert len(o) == 66
    assert "Ball_01_002" not in o            # commented out in the world: not simulated
    assert "RoomCeiling_01_001" not in {m.name for m in sdf.parse_models(base)}
    cb = o["CookingBench_01_001"]            # <pose> is not the last element of this block
    assert cb.pose[:2] == pytest.approx([9.038383, -3.351140])
    assert cb.cls == "cabinet"


def test_every_object_has_a_room(base, rooms):
    gt = V.gt_objects(base, rooms)
    assert all(o["room"] is not None for o in gt)
    by = {o["id"]: o["room"] for o in gt}
    assert by["Bed_01_001"] == "bedroom"
    assert by["SofaC_01_001"] == "living_room"
    assert by["FitnessEquipment_01_001"] == "gym"
    assert by["Refrigerator_01_001"] == "kitchen"


def test_empty_spec_is_byte_identical(base):
    text, changes = V.apply_spec(spec(), base)
    assert text == base and changes == []


def test_move_absolute_and_relative(base):
    text, ch = V.apply_spec(spec({"op": "move", "model": "Trash_01_001", "x": 1.0, "y": -3.0, "yaw": 0.5},
                                 {"op": "move", "model": "Ball_01_003", "dx": 0.5}), base)
    o, b = objs(text), objs(base)
    assert o["Trash_01_001"].pose[:2] == pytest.approx([1.0, -3.0])
    assert o["Trash_01_001"].yaw == pytest.approx(0.5)
    assert o["Trash_01_001"].pose[2] == pytest.approx(b["Trash_01_001"].pose[2])   # z kept
    assert o["Ball_01_003"].pose[0] == pytest.approx(b["Ball_01_003"].pose[0] + 0.5)
    # nothing else moved
    for k in b:
        if k not in ("Trash_01_001", "Ball_01_003"):
            assert o[k].pose == b[k].pose
    assert [c["op"] for c in ch] == ["move", "move"]


def test_remove(base):
    text, _ = V.apply_spec(spec({"op": "remove", "model": "SofaC_01_001"}), base)
    assert "SofaC_01_001" not in objs(text)
    assert len(objs(text)) == 65
    assert "<model name='SofaC_01_001'>" not in text
    assert "<model name='Bed_01_001'>" in text


def test_add_and_duplicate(base):
    text, ch = V.apply_spec(spec({"op": "add", "uri": "Vase_01", "x": 1.0, "y": 2.0},
                                 {"op": "duplicate", "model": "ChairD_01_001", "x": 0.0, "y": 4.6, "yaw": 1.0}), base)
    o = objs(text)
    vase, dup = o["Vase_01_vtest_1"], o["ChairD_01_vtest_2"]
    assert vase.cls == "decoration" and vase.pose[:2] == [1.0, 2.0]
    assert dup.cls == "chair" and dup.uri == o["ChairD_01_001"].uri
    assert dup.pose[2] == pytest.approx(o["ChairD_01_001"].pose[2])
    # new blocks carry the Label plugin (needed for GT segmentation) and sit before the rig
    assert "<label>8</label>" in text[text.find("ChairD_01_vtest_2"):]
    assert text.find("ChairD_01_vtest_2") < text.find('<model name="camera_rig">')
    assert [c["op"] for c in ch] == ["add", "duplicate"]


def test_swap(base):
    b = objs(base)
    text, _ = V.apply_spec(spec({"op": "swap", "a": "Dumbbell_01_001", "b": "Trash_01_002"}), base)
    o = objs(text)
    assert o["Dumbbell_01_001"].pose[:2] == b["Trash_01_002"].pose[:2]
    assert o["Trash_01_002"].pose[:2] == b["Dumbbell_01_001"].pose[:2]
    assert o["Dumbbell_01_001"].pose[2] == b["Dumbbell_01_001"].pose[2]


@pytest.mark.parametrize("op, msg", [
    ({"op": "move", "model": "Nope_01", "x": 0}, "no active model"),
    ({"op": "remove", "model": "Ball_01_002"}, "no active model"),      # commented out
    ({"op": "add", "uri": "NotAModel_01", "x": 0, "y": 0}, "unknown model uri"),
    ({"op": "add", "uri": "Vase_01", "name": "Foo_1", "x": 0, "y": 0}, "known model prefix"),
    ({"op": "duplicate", "model": "ChairA_01_001", "name": "ChairA_01_002", "x": 0, "y": 0}, "already exists"),
    ({"op": "explode", "model": "ChairA_01_001"}, "unknown op"),
])
def test_spec_errors(base, op, msg):
    with pytest.raises(V.SpecError, match=msg):
        V.apply_spec(spec(op), base)


def test_ground_truth_status_and_diff(base, rooms):
    s = spec({"op": "move", "model": "Trash_01_001", "x": 6.0, "y": -2.5},
             {"op": "remove", "model": "SofaC_01_001"},
             {"op": "add", "uri": "Ball_01", "x": -1.0, "y": 4.0})
    text, ch = V.apply_spec(s, base)
    gt = V.build_ground_truth(s, text, ch, rooms, base)
    st = {o["id"]: o["status"] for o in gt["objects"]}
    assert st["Trash_01_001"] == "moved" and st["Ball_01_vtest_1"] == "added" and st["Bed_01_001"] == "unchanged"
    trash = next(o for o in gt["objects"] if o["id"] == "Trash_01_001")
    assert trash["base_room"] == "living_room" and trash["room"] == "kitchen"
    assert [r["id"] for r in gt["removed"]] == ["SofaC_01_001"]
    base_gt = V.build_ground_truth(spec(), base, [], rooms, base)
    d = {x["id"]: x["change"] for x in V.diff_gt(base_gt, gt)}
    assert d == {"Trash_01_001": "moved", "SofaC_01_001": "removed", "Ball_01_vtest_1": "added"}


def test_random_spec_deterministic_and_valid(base, rooms, fs):
    a = V.random_spec("v900", 7, base, rooms, fs)
    b = V.random_spec("v900", 7, base, rooms, fs)
    c = V.random_spec("v900", 8, base, rooms, fs)
    assert a == b and a != c
    assert [op["op"] for op in a["ops"]] == ["move", "move", "remove", "add", "duplicate", "swap"]
    touched = [op.get("model") for op in a["ops"] if op.get("model")] + \
              [x for op in a["ops"] if op["op"] == "swap" for x in (op["a"], op["b"])]
    # duplicate may reuse a model name only as a *source*; moves/removes/swaps are disjoint
    non_dup = [op.get("model") for op in a["ops"] if op["op"] in ("move", "remove")] + touched[-2:]
    assert len(set(non_dup)) == len(non_dup)
    text, ch = V.apply_spec(a, base)
    gt = V.build_ground_truth(a, text, ch, rooms, base)
    # sampled placements (move/add/duplicate) are always clean; swaps inherit someone else's old spot
    sampled = {o["id"] for o in gt["objects"] if o["status"] in ("moved", "added", "duplicated")}
    assert len(sampled) == 4
    assert not [w for w in V.check_placements(gt, rooms, fs) if w.split(":")[0] in sampled]
    for o in gt["objects"]:
        if o["status"] in ("moved", "added", "duplicated"):
            assert o["room"] is not None
            assert fs.clearance(o["pose"][:2]) >= 0.45


def test_spec_roundtrip(tmp_path, base, rooms, fs):
    s = V.random_spec("v901", 3, base, rooms, fs)
    p = tmp_path / "v901.yaml"
    V.dump_spec(s, p)
    loaded = V.load_spec(str(p))
    assert loaded["ops"] == s["ops"] and loaded["seed"] == 3


def test_placement_check_flags_bad_spots(base, rooms, fs):
    s = spec({"op": "move", "model": "Trash_01_001", "x": 20.0, "y": 0.0},            # outside the house
             {"op": "add", "uri": "Vase_01", "x": -6.165, "y": 2.03})                 # on top of the bed
    text, ch = V.apply_spec(s, base)
    gt = V.build_ground_truth(s, text, ch, rooms, base)
    w = "\n".join(V.check_placements(gt, rooms, fs))
    assert "Trash_01_001: outside every room" in w
    assert "Vase_01_vtest_1" in w and "Bed_01_001" in w
    assert math.isinf(fs.tour_distance([0, 0])) is False


def test_dependents_and_floating_warnings(base, rooms, fs):
    models = [m for m in sdf.parse_models(base) if m.is_object]
    by = {m.name: m for m in models}
    assert "Tablet_01_001" in V.dependents(by["CoffeeTable_01_001"], models)
    assert "Tableware_01_001" in V.dependents(by["KitchenTable_01_001"], models)
    assert "Chandelier_01_004" not in V.dependents(by["CoffeeTable_01_001"], models)   # ceiling, not resting
    assert V.dependents(by["ChairA_01_001"], models) == []
    s = spec({"op": "remove", "model": "CoffeeTable_01_001"},
             {"op": "move", "model": "LightC_01_001", "x": 0.0, "y": -4.0})
    text, ch = V.apply_spec(s, base)
    gt = V.build_ground_truth(s, text, ch, rooms, base)
    w = "\n".join(V.check_placements(gt, rooms, fs, base))
    assert "Tablet_01_001 rests on it" in w
    assert "LightC_01_001: z = 2.00 m" in w


@pytest.mark.parametrize("seed", range(20))
def test_random_specs_only_touch_safe_floor_objects(base, rooms, fs, seed):
    models = [m for m in sdf.parse_models(base) if m.is_object]
    hosts = {m.name for m in models if V.dependents(m, models)}
    s = V.random_spec("v902", seed, base, rooms, fs)
    for op in s["ops"]:
        for k in ("model", "a", "b"):
            if k in op:
                assert op[k] not in hosts
        if op["op"] == "swap":
            assert V.model_prefix(op["a"]) in V.SWAPPABLE_PREFIXES and V.model_prefix(op["b"]) in V.SWAPPABLE_PREFIXES
    text, ch = V.apply_spec(s, base)
    gt = V.build_ground_truth(s, text, ch, rooms, base)
    assert not [w for w in V.check_placements(gt, rooms, fs, base) if "float" in w]
