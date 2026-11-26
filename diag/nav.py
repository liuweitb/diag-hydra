"""RAG navigator over a scene graph (kept deliberately simple).

1. serialise the DSG: one chunk per object (class, position, room, nearby objects) and one per room
2. embed chunks + instruction (cloud embeddings, or nomic-embed-text on Ollama), retrieve the top-k *object* chunks by cosine score;
   all room chunks (<= 4) are always given as context
3. a lightweight LLM (cloud by default, or llama3.2:3b on local Ollama; see README) picks one of the retrieved object ids (JSON schema with an enum of those ids), with
   a short reason and a verbalised confidence; token log-probs give a second confidence
4. execution is geometric: success iff the chosen node is within the success radius of the true goal
   in the *current* scene

`run_episode` logs every intermediate step.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from diag import llm
from diag.dsg import SceneGraph, nearest_objects
from diag.tasks import Task, cls_text

SYSTEM = ("You are the language-grounding module of a home robot. You receive a navigation instruction and "
          "entries from the robot's 3D scene graph (rooms and objects). Pick the ONE object the instruction "
          "refers to, using its class, the room it is in, and the objects near it. Answer in JSON.")


@dataclasses.dataclass
class NavConfig:
    llm_model: str = llm.DEFAULT_CHAT_MODEL      # set by DIAG_LLM_BACKEND / DIAG_LLM_MODEL, see diag/llm.py
    embed_model: str = llm.DEFAULT_EMBED_MODEL
    k: int = 8
    seed: int = 0
    temperature: float = 0.0   # 0 = greedy (default); raised only by the llm_reasoning injection
    nearby_k: int = 3
    nearby_radius: float = 2.0


@dataclasses.dataclass
class Chunk:
    id: str           # object id ("O12") or room id
    kind: str         # "object" | "room" | "distractor"
    text: str


def object_chunk(sg: SceneGraph, o, cfg: NavConfig) -> Chunk:
    near = nearest_objects(sg, o, cfg.nearby_k, cfg.nearby_radius)
    near_txt = ", ".join(f"{cls_text(p.cls)} {p.id} ({d:.1f} m)" for p, d in near) or "nothing within 2 m"
    x, y = o.xy
    return Chunk(o.id, "object", f"{o.id}: {cls_text(o.cls)} at ({x:.1f}, {y:.1f}) in the "
                                 f"{sg.room_name(o.room)} (room {o.room}). Near: {near_txt}.")


def room_chunk(sg: SceneGraph, r) -> Chunk:
    members = [o.cls for o in sg.objects if o.room == r.id]
    counts = {}
    for c in members:
        counts[c] = counts.get(c, 0) + 1
    contents = ", ".join(f"{n} {cls_text(c)}" for c, n in sorted(counts.items(), key=lambda x: -x[1])) or "no objects"
    return Chunk(r.id, "room", f"room {r.id}: {r.name}, contains {contents}.")


def serialize(sg: SceneGraph, cfg: NavConfig) -> tuple[list[Chunk], list[Chunk]]:
    return [object_chunk(sg, o, cfg) for o in sg.objects], [room_chunk(sg, r) for r in sg.rooms]


def retrieve(query: str, chunks: list[Chunk], k: int, emb: llm.Embedder, noise: float = 0.0,
             rng: np.random.Generator | None = None) -> list[tuple[Chunk, float]]:
    """Top-k chunks by cosine similarity. `noise` perturbs the document embeddings (retrieval injection)."""
    q = emb.embed([f"search_query: {query}"])[0]
    D = emb.embed([f"search_document: {c.text}" for c in chunks])
    if noise > 0:
        D = D + (rng or np.random.default_rng(0)).normal(0, noise, D.shape).astype(np.float32)
        D /= np.linalg.norm(D, axis=1, keepdims=True)
    s = D @ q
    order = np.argsort(-s, kind="stable")[:k]
    return [(chunks[i], float(s[i])) for i in order]


def build_prompt(instruction: str, rooms: list[Chunk], retrieved: list[tuple[Chunk, float]],
                 hint: str | None = None) -> list[dict]:
    lines = [f"Instruction: {instruction}", "", "Rooms:"] + [f"- {c.text}" for c in rooms]
    lines += ["", "Candidate objects:"] + [f"- {c.text}" for c, _ in retrieved]
    if hint:
        lines += ["", hint]
    lines += ["", "Return JSON: {\"reason\": one short sentence, \"target\": the id of the chosen candidate object, "
              "\"confidence\": your confidence from 0 to 1 that it is the right object}."]
    return [dict(role="system", content=SYSTEM), dict(role="user", content="\n".join(lines))]


def schema(ids: list[str]) -> dict:
    return {"type": "object",
            "properties": {"reason": {"type": "string"},
                           "target": {"type": "string", "enum": ids},
                           "confidence": {"type": "number"}},
            "required": ["reason", "target", "confidence"]}


def run_episode(task: Task, sg: SceneGraph, cfg: NavConfig, emb: llm.Embedder, *,
                extra_chunks: list[Chunk] | None = None, embed_noise: float = 0.0,
                instruction: str | None = None, prompt_hint: str | None = None) -> dict:
    """Run the navigator on `sg` (possibly perturbed) for `task`. Success is judged against task.goal,
    which is the target's true position in the scene the robot is in (task.scene).

    extra_chunks: distractor entries added to the retrieval index. They are shown to the LLM if
    retrieved (taking top-k slots) but are not selectable: they have no node in the graph.
    prompt_hint: extra text appended to the prompt (confusing-prompt injection)."""
    instruction = instruction or task.instruction
    obj_chunks, room_chunks = serialize(sg, cfg)
    pool = obj_chunks + list(extra_chunks or [])
    retrieved = retrieve(instruction, pool, cfg.k, emb, embed_noise, np.random.default_rng(cfg.seed))
    choosable = [c.id for c, _ in retrieved if c.kind == "object"]
    messages = build_prompt(instruction, room_chunks, retrieved, prompt_hint)
    if choosable:
        out = llm.chat_json(cfg.llm_model, messages, schema(choosable), seed=cfg.seed, temperature=cfg.temperature)
    else:   # nothing selectable was retrieved: the navigator gives up
        out = dict(content="", parsed=None, tokens=[], latency_s=0.0, prompt_tokens=0, output_tokens=0)
    parsed = out["parsed"] or {}
    chosen = parsed.get("target")
    lp = llm.value_logprob(out["tokens"], "target")
    node = next((o for o in sg.objects if o.id == chosen), None)
    dist = math.dist(node.xy, task.goal) if node else math.inf
    return dict(
        task_id=task.id, scene=task.scene, build_scene=sg.scene, room_mode=sg.room_mode,
        instruction=instruction, form=task.form, qualifiers=task.qualifiers,
        target_id=task.target_id, target_ids=task.target_ids, goal=task.goal,
        success_radius=task.success_radius, injected_errors=list(task.injected_errors),
        config=dataclasses.asdict(cfg), embed_noise=embed_noise, n_extra_chunks=len(extra_chunks or []),
        extra_chunks=[dict(id=c.id, kind=c.kind, text=c.text) for c in (extra_chunks or [])],
        prompt_hint=prompt_hint,
        retrieved=[dict(id=c.id, kind=c.kind, score=round(s, 4), text=c.text) for c, s in retrieved],
        rooms=[c.text for c in room_chunks],
        prompt=messages[-1]["content"],
        llm_raw=out["content"], llm_parsed=parsed,
        chosen_id=chosen, chosen_cls=node.cls if node else None, chosen_room=node.room if node else None,
        chosen_position=node.position if node else None,
        verbal_confidence=parsed.get("confidence"),
        target_token_prob=lp["prob"], target_min_token_prob=lp["min_token_prob"],
        target_alternatives=lp["alternatives"],
        distance_to_goal=round(dist, 3) if math.isfinite(dist) else None,
        success=bool(dist <= task.success_radius),
        llm_latency_s=round(out["latency_s"], 3), prompt_tokens=out["prompt_tokens"], output_tokens=out["output_tokens"],
    )
