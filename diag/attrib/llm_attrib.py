"""(c) Lightweight LLM attributor: a lightweight model (cloud API or local Ollama, see diag/llm.py) reads a structured failure trace and outputs a
probability for every error type (independent, multi-label).

Prompting:  zero-shot | few-shot (k solved examples from the training split) | evidence-augmented
            (the hand-built features of the probabilistic model, rendered as text) | few-shot+evidence
Readout:    verbal  - JSON with a number in [0, 1] per type
            logprob - JSON with a true/false per type; P(type) = p(true) / (p(true) + p(false)) read
                      from the token log-probs at that value (pre-constraint distribution)
Calibration: per-type Platt scaling on logit(raw p), fitted on the training split (`PlattPerType`).

The trace contains only test-time information (see features.py): instruction, graph rooms, retrieved
entries with scores, the navigator's choice / reason / confidences, and the failure signal.
"""
from __future__ import annotations

import json
import math

import numpy as np
from sklearn.linear_model import LogisticRegression

from diag import llm
from diag.attrib.features import describe, episode_graph, features
from diag.labels import ERROR_TYPES

DEFINITIONS = {
    "stale_graph": "the scene changed after the scene graph was built (the target or the object it is next to "
                   "was moved, added or removed), so the graph shows an outdated layout",
    "missed_detection": "the target object (or the object it is next to) was never detected, so it has no node "
                        "in the scene graph",
    "misclassification": "the target object (or the object it is next to) has a node with the WRONG class label",
    "room_segmentation": "rooms in the scene graph are wrong (merged, split or mislabelled), so an object is listed "
                         "under the wrong room",
    "ambiguous_instruction": "the instruction fits more than one real object, so the robot may pick another valid one",
    "retrieval_failure": "the right node is in the graph and fits the instruction, but the retriever did not put it "
                         "among the candidates",
    "llm_reasoning": "the right node was among the candidates, but the language model chose a node that does not fit "
                     "the instruction",
}

SYSTEM = ("You diagnose why a home robot failed a language navigation task. The robot uses a 3D scene graph, "
          "retrieves candidate objects from it, and a language model picks the target. Several errors can happen "
          "in the same episode. Answer in JSON only.")


def trace_text(ep: dict, sg, with_evidence: bool) -> str:
    lines = [f"Instruction: {ep['instruction']}",
             "Outcome: FAILED - the robot went to the object it chose, but it was not the requested object.",
             "", "Scene graph rooms:"] + [f"- {r}" for r in ep["rooms"]]
    lines += ["", f"Retrieved candidates (top {ep['config']['k']}, with similarity score):"]
    lines += [f"- [{r['score']:.2f}] {r['text']}" for r in ep["retrieved"]]
    reason = (ep.get("llm_parsed") or {}).get("reason", "")
    lines += ["", f"Navigator choice: {ep.get('chosen_id')} (stated confidence {ep.get('verbal_confidence')}, "
                  f"token probability {ep.get('target_token_prob') or 0:.2f}). Reason given: \"{reason}\""]
    if with_evidence:
        lines += ["", "Computed evidence:", describe(features(ep, sg))]
    return "\n".join(lines)


def task_block(readout: str) -> str:
    defs = "\n".join(f"- {k}: {v}" for k, v in DEFINITIONS.items())
    if readout == "verbal":
        ask = ("For EACH error type give the probability (0 to 1) that it contributed to this failure. "
               "Probabilities are independent and do not need to sum to 1.")
    else:
        ask = "For EACH error type answer true if it contributed to this failure, else false. Several can be true."
    return f"Error types:\n{defs}\n\n{ask}"


def schema(readout: str) -> dict:
    t = {"type": "number"} if readout == "verbal" else {"type": "boolean"}
    return {"type": "object", "properties": {k: t for k in ERROR_TYPES}, "required": list(ERROR_TYPES)}


def example_answer(labels: dict, readout: str) -> str:
    if readout == "verbal":
        return json.dumps({k: (0.9 if labels[k] else 0.05) for k in ERROR_TYPES})
    return json.dumps({k: bool(labels[k]) for k in ERROR_TYPES})


def build_messages(ep, sg, readout, with_evidence, shots=()) -> list[dict]:
    msgs = [dict(role="system", content=SYSTEM)]
    for ex_ep, ex_sg in shots:
        msgs.append(dict(role="user", content=trace_text(ex_ep, ex_sg, with_evidence) + "\n\n" + task_block(readout)))
        msgs.append(dict(role="assistant", content=example_answer(ex_ep["labels"], readout)))
    msgs.append(dict(role="user", content=trace_text(ep, sg, with_evidence) + "\n\n" + task_block(readout)))
    return msgs


def bool_probs(tokens: list[dict], content: str) -> dict:
    """P(true) per key from the log-probs of the first token of each boolean value."""
    text, starts = "", []
    for t in tokens:
        starts.append(len(text))
        text += t["token"]
    out = {}
    for k in ERROR_TYPES:
        pos = text.find(f'"{k}"')
        if pos < 0:
            out[k] = None
            continue
        colon = text.find(":", pos)
        vpos = next(i for i in range(colon + 1, len(text)) if not text[i].isspace())
        ti = max(n for n, s in enumerate(starts) if s <= vpos)
        pt = pf = 0.0
        for a in tokens[ti].get("top_logprobs", []):
            tok = a["token"].strip().lower()
            if tok.startswith("t") and "true".startswith(tok[:4]):
                pt += math.exp(a["logprob"])
            elif tok.startswith("f") and "false".startswith(tok[:5]):
                pf += math.exp(a["logprob"])
        if pt + pf == 0:   # fall back on the sampled value
            pt = 1.0 if text[vpos:vpos + 4] == "true" else 0.0
            pf = 1.0 - pt
        out[k] = pt / (pt + pf)
    return out


def attribute(ep, sg, model: str, readout: str, with_evidence: bool, shots=(), seed: int = 0) -> dict:
    msgs = build_messages(ep, sg, readout, with_evidence, shots)
    out = llm.chat_json(model, msgs, schema(readout), seed=seed, top_logprobs=10, num_ctx=16384)
    parsed = out["parsed"] or {}
    if readout == "verbal":
        p = {k: float(np.clip(parsed.get(k, 0.5), 0, 1)) if isinstance(parsed.get(k), (int, float)) else 0.5
             for k in ERROR_TYPES}
    else:
        bp = bool_probs(out["tokens"], out["content"])
        p = {k: (bp[k] if bp[k] is not None else 0.5) for k in ERROR_TYPES}
    return dict(probs=p, raw=out["content"], latency_s=out["latency_s"], prompt_tokens=out["prompt_tokens"],
                output_tokens=out["output_tokens"], valid=bool(out["parsed"]))


class PlattPerType:
    """Per-type logistic map on logit(raw p), fitted on training-split LLM outputs."""

    def fit(self, P_raw, Y):
        Z = np.log(np.clip(P_raw, 1e-4, 1 - 1e-4) / (1 - np.clip(P_raw, 1e-4, 1 - 1e-4)))
        self.m = []
        for k in range(Y.shape[1]):
            y = Y[:, k]
            if y.min() == y.max():
                self.m.append(float(y.mean()))
            else:
                self.m.append(LogisticRegression(C=10.0).fit(Z[:, [k]], y))
        return self

    def predict_proba(self, P_raw):
        Z = np.log(np.clip(P_raw, 1e-4, 1 - 1e-4) / (1 - np.clip(P_raw, 1e-4, 1 - 1e-4)))
        return np.stack([np.full(len(Z), m) if isinstance(m, float) else m.predict_proba(Z[:, [k]])[:, 1]
                         for k, m in enumerate(self.m)], 1)
