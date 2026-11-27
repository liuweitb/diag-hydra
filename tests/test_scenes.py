import math

import numpy as np
import pytest

from diag.paths import BASE_WORLD, SPECS_DIR
from diag.scenes import checks as C
from diag.scenes import geometry as G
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
def lib():
    return V.load_library()


@pytest.fixture(scope="module")
def house(base):
    return V.house_for(base)


def objs(text):
    return {m.name: m for m in sdf.parse_models(text) if m.is_object}


def spec(*ops, vid="vtest", layouts=None):
    return dict(id=vid, description="", layouts=layouts or {}, ops=list(ops))


def problems(b):
    return [str(i) for i in b.issues if i.severity == "problem"]


# --- parsing and plain ops -----------------------------------------------------------------------
def test_parse_base_skips_comments_and_finds_all_poses(base):
    o = objs(base)
    assert len(o) == 66
    assert "Ball_01_002" not in o            # commented out in the world: not simulated
    assert "RoomCeiling_01_001" not in {m.name for m in sdf.parse_models(base)}
    cb = o["CookingBench_01_001"]            # <pose> is not the last element of this block
    assert cb.pose[:2] == pytest.approx([9.038383, -3.351140])
    assert cb.cls == "cabinet"


def test_regions_and_base_functions(rooms):
    assert [r.region for r in rooms] == ["west_north", "west_south", "centre", "alcove", "east"]
    assert [r.id for r in rooms] == ["bedroom", "bedroom", "living_room", "gym", "kitchen"]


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
    for k in b:                                                                     # nothing else moved
        if k not in ("Trash_01_001", "Ball_01_003"):
            assert o[k].pose == b[k].pose
    assert [c["op"] for c in ch] == ["move", "move"]


def test_remove(base):
    text, _ = V.apply_spec(spec({"op": "remove", "model": "SofaC_01_001"}), base)
    assert "SofaC_01_001" not in objs(text)
    assert len(objs(text)) == 65
    assert "<model name='SofaC_01_001'>" not in text and "<model name='Bed_01_001'>" in text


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
    assert o["Dumbbell_01_001"].pose[:2] == pytest.approx(b["Trash_01_002"].pose[:2])
    assert o["Trash_01_002"].pose[:2] == pytest.approx(b["Dumbbell_01_001"].pose[:2])
    assert o["Dumbbell_01_001"].pose[2] == b["Dumbbell_01_001"].pose[2]


@pytest.mark.parametrize("op, msg", [
    ({"op": "move", "model": "Nope_01", "x": 0}, "no model named"),
    ({"op": "remove", "model": "Ball_01_002"}, "no model named"),        # commented out
    ({"op": "add", "uri": "NotAModel_01", "x": 0, "y": 0}, "unknown model uri"),
    ({"op": "add", "uri": "Vase_01", "name": "Foo_1", "x": 0, "y": 0}, "known model prefix"),
    ({"op": "duplicate", "model": "ChairA_01_001", "name": "ChairA_01_002", "x": 0, "y": 0}, "already exists"),
    ({"op": "explode", "model": "ChairA_01_001"}, "unknown op"),
    ({"op": "move", "group": "nope", "x": 0}, "unknown group"),
    ({"op": "move", "group": "bed_set", "model": "Bed_01_001", "x": 0}, "exactly one of"),
])
def test_spec_errors(base, op, msg):
    with pytest.raises(V.SpecError, match=msg):
        V.apply_spec(spec(op), base)


@pytest.mark.parametrize("layouts, msg", [
    ({"attic": "base"}, "unknown room function"), ({"bedroom": "nope"}, "no layout"),
    ({"bedroom": "alcove", "gym": "base"}, "region alcove is used by both"),
    ({"bedroom": "north_half"}, r"no room in region\(s\) \['west_south'\]"),
    ({"bedroom": "alcove", "gym": "west_south", "dining_room": "west_north", "kitchen": "table_rotated"},
     "kitchen/table_rotated and dining_room/west_north both move"),
])
def test_layout_errors(base, layouts, msg):
    with pytest.raises(V.SpecError, match=msg):
        V.evaluate(spec(layouts=layouts), base)


# --- groups, support and carrying ----------------------------------------------------------------
def test_support_map_in_base(base, house):
    sup = V.support_map([m for m in sdf.parse_models(base) if m.is_object or m.cls == "carpet"], house)
    assert sup["TV_01_001"] == "TVCabinet_01_001"
    assert sup["Tablet_01_001"] == "CoffeeTable_01_001"
    assert sup["DeskPortraitA_02"] == "CoffeeTable_01_001"           # on the lower shelf
    assert sup["Tableware_01_001"] == "KitchenTable_01_001"
    assert sup["DeskPortraitC_01"] == "NightStand_01_001"
    assert sup["Vase_01_001"] == "Board_01_001"                       # wall shelf
    assert "Chandelier_01_004" not in sup and "ChairA_01_001" not in sup and "CoffeeTable_01_001" not in sup


def test_group_move_is_rigid_and_carries(base, lib):
    names = lib.groups["dining_set"] + ["Tableware_01_001"]
    text, ch = V.apply_spec(spec({"op": "move", "group": "dining_set", "x": 3.3, "y": 0.7, "dyaw": math.pi / 2}), base)
    a, b = objs(base), objs(text)
    assert b["KitchenTable_01_001"].pose[:2] == pytest.approx([3.3, 0.7])
    for p in names:
        for q in names:
            assert math.dist(b[p].xy, b[q].xy) == pytest.approx(math.dist(a[p].xy, a[q].xy), abs=1e-5)
        assert sdf.yaw_wrap(b[p].yaw - a[p].yaw - math.pi / 2) == pytest.approx(0, abs=1e-5)
    assert {c["id"] for c in ch} == set(names)
    assert next(c for c in ch if c["id"] == "Tableware_01_001")["via"] == "KitchenTable_01_001"


def test_remove_takes_what_rests_on_it_unless_carry_false(base, rooms, house):
    text, _ = V.apply_spec(spec({"op": "remove", "model": "TVCabinet_01_001"}), base)
    assert not {"TVCabinet_01_001", "TV_01_001", "SecurityCamera_01_001"} & set(objs(text))
    s = spec({"op": "remove", "model": "TVCabinet_01_001", "carry": False})
    b = V.evaluate(s, base)
    assert "TV_01_001" in objs(b.text)
    assert any("SecurityCamera_01_001: floats" in p for p in problems(b))


# --- checks --------------------------------------------------------------------------------------
def test_base_house_is_clean(base, rooms):
    b = V.evaluate(spec(), base)
    assert b.issues == []
    assert not b.tour.failed and max(d for _, d in b.tour.snapped) < 1.0
    # planned tour stays inside the house (it used to escape through the unknown outside region)
    assert all(V.room_of(p, rooms) is not None for p in b.tour.path[::5])


def test_structure_map_and_outside(house):
    g = house.grid
    assert house.wall_dist[g.to_cell((-6.1, -1.5))] < 0.1      # bedroom partition wall (drawn as its 2 faces)
    assert house.outside[g.to_cell((0.0, -8.0))] and house.outside[g.to_cell((-9.9, 4.5))]
    assert not house.outside[g.to_cell((0.0, 0.0))] and not house.structure[g.to_cell((0.0, 0.0))]
    assert house.wall_dist[g.to_cell((-6.0, 2.9))] < 0.2         # next to the bedroom north wall


@pytest.mark.parametrize("op, expect", [
    ({"op": "move", "model": "Bed_01_001", "x": -3.5}, "Bed_01_001: overlaps Wardrobe_01_001"),
    ({"op": "move", "model": "Bed_01_001", "y": -1.0}, "Bed_01_001: intersects a wall"),
    ({"op": "move", "model": "Trash_01_001", "x": 20.0, "y": 0.0}, "Trash_01_001: outside every room"),
    ({"op": "move", "model": "LightC_01_001", "x": 0.0, "y": -3.0}, "LightC_01_001: floats"),
])
def test_checks_flag_impossible_placements(base, rooms, op, expect):
    b = V.evaluate(spec(op), base)
    assert any(p.startswith(expect) for p in problems(b)), problems(b)


def test_checks_note_free_standing_bed_and_builtin(base, rooms):
    b = V.evaluate(spec({"op": "move", "group": "bed_set", "y": 0.2},
                        {"op": "move", "model": "Chandelier_01_004", "dx": 0.5}), base)
    notes = [str(i) for i in b.issues if i.severity == "note"]
    assert any(n.startswith("Bed_01_001: its back is") for n in notes)
    assert any(n.startswith("Chandelier_01_004: is a built-in") for n in notes)
    assert not problems(b)


def test_blocked_doorway_makes_room_unreachable(base, rooms):
    # a wardrobe across the bedroom's only opening (x = -2.45, y in [-2.8, 0.6])
    ops = [{"op": "add", "uri": "Wardrobe_01", "x": -2.75, "y": y, "yaw": 0, "name": f"Wardrobe_t{i}"}
           for i, y in enumerate((-2.4, -1.4, -0.4, 0.4))]
    b = V.evaluate(spec(*ops), base)
    assert "region west_north can no longer be reached on foot" in problems(b)


def test_front_directions_match_the_base_house(base):
    o = objs(base)
    f = C.front_world(o["ChairA_01_001"])                 # south of the dining table, facing it
    assert f[1] > 0.9
    assert C.front_world(o["Bed_01_001"])[1] < -0.9      # headboard on the north wall
    assert C.front_world(o["TVCabinet_01_001"])[1] > 0.9  # against the south wall


# --- curated library and specs -------------------------------------------------------------------
def _layout_ids():
    lib = V.load_library()
    return [f"{f}/{n}" for f, lays in lib.layouts.items() for n in lays if n != "base"]


@pytest.mark.parametrize("item", _layout_ids())
def test_every_layout_fits_in_a_problem_free_house(base, lib, item):
    f, name = item.split("/")
    s = V.compose_spec("vt", 0, base, lib, fixed={f: name}, p_base=50.0, tries=10)
    b = V.evaluate(s, base, lib)
    assert not problems(b)
    assert b.gt["layouts_used"].count(item) == 1


def test_room_plans_cover_every_region_once(lib):
    from diag.scenes.rooms import base_functions

    plans = V.room_plans(lib)
    assert len(plans) > 50
    for p in plans:
        regs = [r for f, n in p.items() for r in lib.layout(f, n)["regions"]]
        assert sorted(regs) == sorted(base_functions())
        assert {"bedroom", "living_room", "kitchen", "gym"} <= set(p)
    # the user-requested kind of plan exists: dining room where the bedroom was
    assert any(p.get("dining_room") == "west_north" and p["bedroom"] != "north_half" for p in plans)


@pytest.mark.parametrize("vid", sorted(p.stem for p in SPECS_DIR.glob("*.yaml")))
def test_every_spec_is_problem_free(base, rooms, lib, vid):
    s = V.load_spec(vid)
    b = V.evaluate(s, base, lib)
    assert not problems(b)
    if vid != "v000":
        assert sum(o["status"] != "unchanged" for o in b.gt["objects"]) >= 10   # big changes, not a few chairs


def test_bed_moves_in_every_variant_that_rearranges_the_bedroom(base, rooms, lib):
    for p in sorted(SPECS_DIR.glob("*.yaml")):
        s = V.load_spec(p.stem)
        if s["layouts"].get("bedroom", "base") in ("base", "north_half"):     # these keep the bed in place
            continue
        text, _ = V.apply_spec(s, base, lib)
        assert math.dist(objs(text)["Bed_01_001"].xy, objs(base)["Bed_01_001"].xy) > 1.0, p.stem


def test_ground_truth_status_and_diff(base, rooms):
    s = spec({"op": "move", "model": "Trash_01_001", "x": 6.0, "y": -2.5},
             {"op": "remove", "model": "SofaC_01_001"},
             {"op": "add", "uri": "Ball_01", "x": -1.0, "y": 4.0},
             {"op": "move", "model": "Ball_01_vtest_1", "dx": 0.2})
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


def test_spec_roundtrip(tmp_path):
    s = dict(id="v901", description='a "quoted" one', seed=3, layouts={"bedroom": "bed_west"},
             ops=[{"op": "move", "model": "Trash_01_002", "x": -3.3, "y": 1.0}])
    p = tmp_path / "v901.yaml"
    V.dump_spec(s, p)
    loaded = V.load_spec(str(p))
    assert loaded["ops"] == s["ops"] and loaded["layouts"] == s["layouts"] and loaded["description"] == s["description"]


def test_compose_is_seeded_and_problem_free(base, rooms, lib):
    a = V.compose_spec("v900", 7, base, lib)
    assert a == V.compose_spec("v900", 7, base, lib)
    assert set(a["layouts"]) <= set(lib.layouts)
    assert not problems(V.evaluate(a, base, lib))
    pinned = V.compose_spec("v900", 7, base, lib, fixed={"bedroom": "alcove"})
    assert pinned["layouts"]["bedroom"] == "alcove" and pinned["layouts"]["gym"] == "west_south"


def test_build_writes_tour_map_and_retires_stale_dsg(tmp_path, base, rooms):
    out, gt, _ = V.build_variant(spec(vid="vt"), out_root=tmp_path, plot=False)
    assert (out / "map.yaml").exists() and (out / "map.pgm").exists() and (out / "tour.csv").exists()
    (out / "hydra" / "backend").mkdir(parents=True)
    (out / "hydra" / "backend" / "dsg.json").write_text("{}")
    V.build_variant(spec(vid="vt"), out_root=tmp_path, plot=False)     # same world: DSG kept
    assert (out / "hydra" / "backend" / "dsg.json").exists()
    _, gt2, _ = V.build_variant(spec({"op": "remove", "model": "Ball_01_001"}, vid="vt"), out_root=tmp_path,
                                plot=False)
    assert not (out / "hydra").exists() and gt2["retired_dsg"]
    assert list((out / "stale").glob("*/hydra/backend/dsg.json"))
    # the written map is readable the way tour_driver reads it (0 = occupied, 254 = free)
    g = G.Grid.from_map(out / "map.yaml")
    from PIL import Image
    img = np.array(Image.open(out / "map.pgm"))
    assert img.shape == g.shape and set(np.unique(img)) <= {0, 254}


# --- rooms that move -----------------------------------------------------------------------------
def test_relocated_rooms_relabel_ground_truth(base, lib):
    b = V.evaluate(spec(layouts={"bedroom": "alcove", "gym": "west_south", "dining_room": "west_north"}), base, lib)
    assert not problems(b)
    assert b.gt["room_plan"] == {"alcove": "bedroom", "west_south": "gym", "west_north": "dining_room",
                                 "centre": "living_room", "east": "kitchen"}
    o = {x["id"]: x for x in b.gt["objects"]}
    assert o["Bed_01_001"]["room"] == "bedroom" and o["Bed_01_001"]["base_room"] == "bedroom"
    assert o["KitchenTable_01_001"]["room"] == "dining_room" and o["KitchenTable_01_001"]["base_room"] == "kitchen"
    assert o["FitnessEquipment_01_001"]["room"] == "gym"
    assert o["TV_02_001"]["room"] == "dining_room"            # unchanged, but its room changed function
    assert o["TV_02_001"]["status"] == "unchanged"
    names = {r["region"]: r["name"] for r in b.gt["rooms"]}
    assert names["west_north"] == "dining room"


def test_furniture_must_match_its_room(base, lib):
    s = spec({"op": "move", "group": "bed_set", "x": -6.17, "y": 2.03, "yaw": 0},     # bed back to the old spot
             layouts={"bedroom": "alcove", "gym": "west_south", "dining_room": "west_north"})
    s["ops"].append({"op": "move", "group": "dining_set", "x": 6.55, "y": 0.95, "yaw": -1.56})
    b = V.evaluate(s, base, lib)
    assert any(p.startswith("Bed_01_001: a bed does not belong in the dining room (west_north)") for p in problems(b))


def test_scene_rooms_and_task_text(tmp_path, base, lib, monkeypatch):
    import json

    from diag.scenes import rooms as R
    from diag.tasks import ROOM_TEXT

    b = V.evaluate(spec(layouts={"bedroom": "alcove", "gym": "west_south", "dining_room": "west_north"}), base, lib)
    (tmp_path / "vx").mkdir()
    json.dump(b.gt, open(tmp_path / "vx" / "gt.json", "w"))
    monkeypatch.setattr(R, "VARIANTS_OUT", tmp_path)
    rs = R.scene_rooms("vx")
    assert R.room_of((1.2, 4.4), rs) == "bedroom" and R.room_of((-6.0, 0.5), rs) == "dining_room"
    assert R.room_of((1.2, 4.4), R.scene_rooms("nope")) == "gym"          # unknown scene: base house
    u = {rid: c for rid, _, c in R.unique_rooms(R.load_rooms())}
    assert len(u) == 4 and -6.5 < u["bedroom"][0] < -5.5 and -1.5 < u["bedroom"][1] < -0.5   # both west regions
    assert ROOM_TEXT["dining_room"] == "dining room"
