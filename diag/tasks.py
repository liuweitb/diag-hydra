"""Navigation tasks with ground truth, generated from a scene variant's gt.json.

An instruction is a set of *qualifiers* over the ground-truth objects of the scene the robot is in:

    cls   (always)   "the chair"
    room  (optional) "... in the kitchen"
    ref   (optional) "... next to the table"   (some object of class ref within REL_RADIUS)

`matches(q, objects)` returns every GT object satisfying the qualifiers. A task is generated for a
target only with qualifier sets that single it out (|matches| == 1); the task stores the qualifiers so
that an *ambiguous instruction* error can later be injected by dropping one (then |matches| > 1).

Attributes (colour, size, ...) are not used: the DSG only has class labels, so attribute words could
never be grounded and would just add noise.
"""
from __future__ import annotations

import dataclasses
import json
import math
import pathlib

import numpy as np
from diag.scenes.rooms import function_text

REL_RADIUS = 1.5          # m: "next to" holds if an object of the reference class is this close
# A generated (unambiguous) task must stay unambiguous under DSG position noise: no *other* instance may
# satisfy the relation even with the radius widened by this margin (DSG centroids vs. model origins
# differ by up to a few tens of cm, which otherwise flips borderline "next to" relations).
REL_MARGIN = 0.5
SUCCESS_RADIUS = 1.0      # m: default success radius around the goal
ROOM_TEXT = function_text()   # room function id -> text, e.g. dining_room -> "dining room" (scenes/rooms.yaml)
CLASS_TEXT = {"tv": "TV", "trashcan": "trash can", "fitness_equipment": "fitness equipment"}
# Classes that make poor *targets* (tiny, on walls/ceiling, rarely detected) are still allowed as
# references. Paintings are kept as targets but are subsampled by the dataset builder.
VERBS = ("Go to", "Navigate to", "Find", "Take me to")
REL_WORDS = ("next to", "near", "beside")
FORMS = ("cls", "cls_room", "cls_ref", "cls_ref_room")


def cls_text(c: str) -> str:
    return CLASS_TEXT.get(c, c.replace("_", " "))


@dataclasses.dataclass
class Task:
    id: str
    scene: str                  # scene (variant) the robot is in: GT, goal, success are evaluated here
    instruction: str
    form: str                   # which qualifiers are used (one of FORMS)
    qualifiers: dict            # {"cls": .., "room": .. | None, "ref": .. | None}
    target_id: str              # intended target (GT model id)
    target_ids: list[str]       # all GT objects satisfying the instruction (== [target_id] if unambiguous)
    ref_ids: list[str]          # GT objects that make the "next to" relation true for the target
    goal: list[float]           # x, y of the intended target
    success_radius: float = SUCCESS_RADIUS
    injected_errors: list[str] = dataclasses.field(default_factory=list)

    def to_dict(self):
        return dataclasses.asdict(self)


def related(o: dict, ref_cls: str, objects: list[dict], radius: float = REL_RADIUS) -> list[str]:
    return [p["id"] for p in objects if p["cls"] == ref_cls and p["id"] != o["id"]
            and math.dist(o["pose"][:2], p["pose"][:2]) <= radius]


def matches(q: dict, objects: list[dict], radius: float = REL_RADIUS) -> list[str]:
    out = []
    for o in objects:
        if o["cls"] != q["cls"]:
            continue
        if q.get("room") and o["room"] != q["room"]:
            continue
        if q.get("ref") and not related(o, q["ref"], objects, radius):
            continue
        out.append(o["id"])
    return out


def realize(q: dict, rng: np.random.Generator) -> str:
    s = f"{VERBS[rng.integers(len(VERBS))]} the {cls_text(q['cls'])}"
    if q.get("ref"):
        s += f" {REL_WORDS[rng.integers(len(REL_WORDS))]} the {cls_text(q['ref'])}"
    if q.get("room"):
        s += f" in the {ROOM_TEXT.get(q['room'], q['room'])}"
    return s + "."


def best_ref(o: dict, objects: list[dict]) -> str | None:
    """Reference class for `o`: class of the nearest other-class object within REL_RADIUS."""
    cands = sorted((math.dist(o["pose"][:2], p["pose"][:2]), p["cls"]) for p in objects
                   if p["cls"] != o["cls"] and p["id"] != o["id"])
    for d, c in cands:
        if d <= REL_RADIUS:
            return c
    return None


def qualifier_sets(o: dict, objects: list[dict]) -> dict[str, dict]:
    ref = best_ref(o, objects)
    qs = {"cls": dict(cls=o["cls"], room=None, ref=None),
          "cls_room": dict(cls=o["cls"], room=o["room"], ref=None)}
    if ref:
        qs["cls_ref"] = dict(cls=o["cls"], room=None, ref=ref)
        qs["cls_ref_room"] = dict(cls=o["cls"], room=o["room"], ref=ref)
    return qs


def generate_tasks(gt: dict, seed: int = 0, unambiguous_only: bool = True) -> list[Task]:
    """All (target, form) tasks for a scene. With unambiguous_only, keep only forms that single out the
    target; a target that cannot be singled out by any form gets no task."""
    rng = np.random.default_rng(seed)
    objects = gt["objects"]
    tasks = []
    for o in objects:
        for form, q in qualifier_sets(o, objects).items():
            m = matches(q, objects)
            assert o["id"] in m
            if unambiguous_only and (len(m) != 1 or matches(q, objects, REL_RADIUS + REL_MARGIN) != m):
                continue
            refs = related(o, q["ref"], objects) if q["ref"] else []
            tasks.append(Task(id=f"{gt['variant']}:{o['id']}:{form}", scene=gt["variant"],
                              instruction=realize(q, rng), form=form, qualifiers=q, target_id=o["id"],
                              target_ids=m, ref_ids=refs, goal=[round(v, 3) for v in o["pose"][:2]]))
    return tasks


def drop_qualifier(task: Task, gt: dict, rng: np.random.Generator) -> Task | None:
    """Ambiguous-instruction injection: remove one qualifier so that >1 GT instance matches.
    Returns None if no single removal makes the instruction ambiguous."""
    q = task.qualifiers
    options = []
    for k in ("room", "ref"):
        if q.get(k):
            q2 = dict(q, **{k: None})
            m = matches(q2, gt["objects"])
            if len(m) > 1:
                options.append((k, q2, m))
    if not options:
        return None
    k, q2, m = options[rng.integers(len(options))]
    form = "cls" + ("_ref" if q2["ref"] else "") + ("_room" if q2["room"] else "")
    refs = related(next(o for o in gt["objects"] if o["id"] == task.target_id), q2["ref"], gt["objects"]) if q2["ref"] else []
    return dataclasses.replace(task, id=task.id + f":amb-{k}", instruction=realize(q2, rng), form=form,
                               qualifiers=q2, target_ids=m, ref_ids=refs,
                               injected_errors=sorted(set(task.injected_errors) | {"ambiguous_instruction"}))


def save_tasks(tasks: list[Task], path: str | pathlib.Path):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for t in tasks:
            f.write(json.dumps(t.to_dict()) + "\n")


def load_tasks(path) -> list[Task]:
    return [Task(**json.loads(line)) for line in open(path)]
