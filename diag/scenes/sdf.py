"""Minimal, format-preserving reader/editor for the generated small-house world SDF.

The world is edited as text (not re-serialised XML) so a variant differs from the base only in the
lines that were actually changed, and so `summarize_dsg.py` and gz-sim see the exact same layout.

Only *active* top-level models written as `<model name='...'>` (single quotes) are considered:
models inside `<!-- ... -->` comments are not in the simulation and are skipped, and the camera rig
(`<model name="camera_rig">`, double quotes) is never touched.
"""
from __future__ import annotations

import dataclasses
import math
import re

from diag.paths import LABEL_NAMES, OBJECT_LABELS, label_for_model

MODEL_RE = re.compile(r"<model name='([^']+)'>(.*?)</model>", re.S)
COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
URI_RE = re.compile(r"<uri>model://([^<]+)</uri>")
POSE_RE = re.compile(r"<pose[^>]*>([^<]+)</pose>")
RIG_MARKER = '<model name="camera_rig">'
URI_PREFIX = "aws_robomaker_residential_"


@dataclasses.dataclass
class Model:
    name: str
    uri: str                 # e.g. aws_robomaker_residential_ChairA_01
    pose: list[float]        # x y z roll pitch yaw (world frame)
    label: int | None        # semantic label id (None = not in label space)
    span: tuple[int, int]    # [start, end) of the <model> block in the text

    @property
    def cls(self) -> str:
        return LABEL_NAMES.get(self.label, "unknown") if self.label is not None else "unlabeled"

    @property
    def is_object(self) -> bool:
        return self.label in OBJECT_LABELS

    @property
    def xy(self) -> tuple[float, float]:
        return self.pose[0], self.pose[1]

    @property
    def yaw(self) -> float:
        return self.pose[5]


def _comment_spans(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in COMMENT_RE.finditer(text)]


def _in_spans(pos: int, spans) -> bool:
    return any(a <= pos < b for a, b in spans)


def _pose_match(block: str):
    """The model's own <pose> (after </include>; the include itself carries no pose here)."""
    tail_start = block.find("</include>")
    tail = block[tail_start:] if tail_start >= 0 else block
    m = POSE_RE.search(tail)
    return m, (tail_start if tail_start >= 0 else 0)


def parse_models(text: str) -> list[Model]:
    """All active (non-commented) single-quoted top-level models, in file order."""
    comments = _comment_spans(text)
    out = []
    for m in MODEL_RE.finditer(text):
        if _in_spans(m.start(), comments):
            continue
        name, block = m.group(1), m.group(2)
        uri_m = URI_RE.search(block)
        pose_m, _ = _pose_match(block)
        if uri_m is None or pose_m is None:
            raise ValueError(f"model {name!r}: could not find <uri> or <pose>")
        pose = [float(v) for v in pose_m.group(1).split()]
        pose += [0.0] * (6 - len(pose))
        out.append(Model(name, uri_m.group(1), pose, label_for_model(name), m.span()))
    return out


def format_pose(pose) -> str:
    return " ".join(f"{v:.6f}".rstrip("0").rstrip(".") if v != 0 else "0" for v in pose)


def set_pose(text: str, model: Model, pose) -> str:
    a, b = model.span
    block = text[a:b]
    pose_m, off = _pose_match(block)
    # pose_m indices are relative to the tail; shift back into the block, then into the text
    s, e = pose_m.span(1)
    s, e = a + off + s, a + off + e
    return text[:s] + format_pose(pose) + text[e:]


def remove_model(text: str, model: Model) -> str:
    a, b = model.span
    # also drop the indentation before the block and the newline after it
    line_start = text.rfind("\n", 0, a) + 1
    if text[line_start:a].strip() == "":
        a = line_start
    if text[b:b + 1] == "\n":
        b += 1
    return text[:a] + text[b:]


def model_block(name: str, uri: str, pose) -> str:
    label = label_for_model(name)
    if label is None:
        raise ValueError(f"name {name!r} does not start with a known model prefix (see labels.MODEL_TO_LABEL)")
    return (
        f"\t<model name='{name}'>\n"
        "        <static>true</static>\n"
        "        <include>\n"
        f"            <uri>model://{uri}</uri>\n"
        f'        <plugin filename="gz-sim-label-system" name="gz::sim::systems::Label"><label>{label}</label></plugin>\n'
        "        </include>\n"
        f"        <pose frame=''>{format_pose(pose)}</pose>\n"
        "\t</model>\n"
    )


def add_model(text: str, name: str, uri: str, pose) -> str:
    """Insert a new model just before the camera rig (or </world> if there is no rig)."""
    idx = text.find(RIG_MARKER)
    if idx < 0:
        idx = text.find("</world>")
    idx = text.rfind("\n", 0, idx) + 1
    return text[:idx] + model_block(name, uri, pose) + text[idx:]


def yaw_wrap(yaw: float) -> float:
    return math.atan2(math.sin(yaw), math.cos(yaw))
