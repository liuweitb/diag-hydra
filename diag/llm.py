"""Minimal local Ollama client (stdlib only): structured-JSON chat with token log-probs, and cached
embeddings. Everything runs against http://localhost:11434; no cloud APIs."""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import sqlite3
import time
import urllib.request

import numpy as np

from diag.paths import DATASET_DIR

OLLAMA = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
if not OLLAMA.startswith("http"):
    OLLAMA = "http://" + OLLAMA


def _post(endpoint: str, payload: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(f"{OLLAMA}/api/{endpoint}", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def chat_json(model: str, messages: list[dict], schema: dict, seed: int = 0, temperature: float = 0.0,
              top_logprobs: int = 5, num_ctx: int = 8192) -> dict:
    """One deterministic structured-output call. Returns dict(content, parsed, tokens, latency_s, ...)."""
    t0 = time.perf_counter()
    r = _post("chat", dict(model=model, messages=messages, stream=False, format=schema, logprobs=True,
                           top_logprobs=top_logprobs, keep_alive="30m",
                           options=dict(temperature=temperature, seed=seed, num_ctx=num_ctx)))
    latency = time.perf_counter() - t0
    content = r["message"]["content"]
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        parsed = None
    return dict(content=content, parsed=parsed, tokens=r.get("logprobs") or [], latency_s=latency,
                prompt_tokens=r.get("prompt_eval_count"), output_tokens=r.get("eval_count"))


def value_token_span(tokens: list[dict], key: str) -> tuple[int, int] | None:
    """Token index range [i, j) covering the JSON string value of `key` in the generated text."""
    text, starts = "", []
    for t in tokens:
        starts.append(len(text))
        text += t["token"]
    k = text.find(f'"{key}"')
    if k < 0:
        return None
    q1 = text.find('"', text.find(":", k) + 1)
    q2 = text.find('"', q1 + 1)
    if q1 < 0 or q2 < 0:
        return None
    i = max(n for n, s in enumerate(starts) if s <= q1 + 1)          # token containing first value char
    j = max(n for n, s in enumerate(starts) if s < q2) + 1           # token containing last value char
    return i, j


def value_logprob(tokens: list[dict], key: str) -> dict:
    """Sequence log-prob of the generated value for `key`, plus the per-token alternatives at the most
    uncertain value token (where the model actually chose between candidates)."""
    span = value_token_span(tokens, key)
    if span is None:
        return dict(logprob=None, prob=None, min_token_prob=None, alternatives=[])
    toks = tokens[span[0]:span[1]]
    lp = sum(t["logprob"] for t in toks)
    weakest = min(toks, key=lambda t: t["logprob"])
    return dict(logprob=lp, prob=math.exp(lp), min_token_prob=math.exp(weakest["logprob"]),
                alternatives=[(a["token"], round(math.exp(a["logprob"]), 4)) for a in weakest.get("top_logprobs", [])])


class Embedder:
    """Ollama embeddings with an sqlite cache keyed by (model, text)."""

    def __init__(self, model: str = "nomic-embed-text", cache: pathlib.Path | None = None):
        self.model = model
        cache = cache or DATASET_DIR / "cache" / "embeddings.sqlite"
        cache.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cache)
        self.db.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB)")

    def _key(self, text):
        return hashlib.sha1(f"{self.model}\0{text}".encode()).hexdigest()

    def embed(self, texts: list[str]) -> np.ndarray:
        keys = [self._key(t) for t in texts]
        found = dict(self.db.execute(f"SELECT key, vec FROM emb WHERE key IN ({','.join('?' * len(keys))})", keys))
        missing = [(k, t) for k, t in zip(keys, texts) if k not in found]
        for b in range(0, len(missing), 64):
            batch = missing[b:b + 64]
            vecs = _post("embed", dict(model=self.model, input=[t for _, t in batch], keep_alive="30m"))["embeddings"]
            for (k, _), v in zip(batch, vecs):
                found[k] = np.asarray(v, np.float32).tobytes()
                self.db.execute("INSERT OR REPLACE INTO emb VALUES (?, ?)", (k, found[k]))
        self.db.commit()
        out = np.stack([np.frombuffer(found[k], np.float32) for k in keys])
        return out / np.linalg.norm(out, axis=1, keepdims=True)
