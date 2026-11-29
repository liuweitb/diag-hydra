"""Minimal LLM client (stdlib only): structured-JSON chat with token log-probs, and cached embeddings.

Two backends, chosen with environment variables (a `.env` file in the repo root is read too):

  DIAG_LLM_BACKEND   openai (default) | ollama
      openai = any OpenAI-compatible API (/v1/chat/completions, /v1/embeddings): OpenAI, Together,
               Fireworks, OpenRouter, Groq, or a self-hosted server (vLLM, llama.cpp llama-server,
               SGLang, LM Studio, Ollama's /v1) on this machine or another one
      ollama = a local Ollama server (the original setup)
  DIAG_LLM_BASE_URL  default https://api.openai.com/v1 (openai) / $OLLAMA_HOST or http://localhost:11434 (ollama)
  DIAG_LLM_API_KEY   API key (falls back on OPENAI_API_KEY for api.openai.com only); not needed for ollama
                     or most self-hosted servers
  DIAG_LLM_MODEL     default chat model: gpt-5.4-nano (openai) / llama3.2:3b (ollama)

  DIAG_EMBED_BACKEND, DIAG_EMBED_BASE_URL, DIAG_EMBED_API_KEY
                     same for embeddings; default to the chat settings above
  DIAG_EMBED_MODEL   default embedding model: text-embedding-3-small (openai) / nomic-embed-text (ollama)

  DIAG_MODEL_ALIASES comma-separated name=provider_name pairs, e.g.
                     "llama3.2:3b=meta-llama/Llama-3.2-3B-Instruct-Turbo". Applied to every model name
                     before a request, so episode records that name the local models (oracle replay,
                     demos) can be re-run on a cloud provider that hosts them under another name.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import re
import sqlite3
import time
import urllib.error
import urllib.request

import numpy as np

from diag.paths import DATASET_DIR

_REPO = pathlib.Path(__file__).resolve().parents[1]


def _load_dotenv(path: pathlib.Path = _REPO / ".env") -> None:
    """KEY=VALUE lines; never overrides variables already set in the environment."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.removeprefix("export ").split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))


_load_dotenv()

_DEFAULTS = {"openai": dict(url="https://api.openai.com/v1", chat="gpt-5.4-nano", embed="text-embedding-3-small"),
             "ollama": dict(url=os.environ.get("OLLAMA_HOST", "http://localhost:11434"), chat="llama3.2:3b",
                            embed="nomic-embed-text")}


def _endpoint(prefix: str) -> tuple[str, str, str]:
    """(backend, base_url, api_key) for prefix "LLM" or "EMBED"."""
    env = os.environ.get
    backend = (env(f"DIAG_{prefix}_BACKEND") or env("DIAG_LLM_BACKEND") or "openai").lower()
    if backend not in _DEFAULTS:
        raise ValueError(f"DIAG_{prefix}_BACKEND must be one of {list(_DEFAULTS)}, got {backend!r}")
    same = backend == (env("DIAG_LLM_BACKEND") or "openai").lower()
    url = env(f"DIAG_{prefix}_BASE_URL") or (same and env("DIAG_LLM_BASE_URL")) or _DEFAULTS[backend]["url"]
    url = url.rstrip("/")
    if not url.startswith("http"):
        url = "http://" + url
    # OPENAI_API_KEY is only a fallback for OpenAI itself: never send it to a self-hosted / other server
    key = (env(f"DIAG_{prefix}_API_KEY") or (same and env("DIAG_LLM_API_KEY"))
           or (env("OPENAI_API_KEY") if "api.openai.com" in url else "") or "")
    return backend, url, key


CHAT_BACKEND, CHAT_URL, CHAT_KEY = _endpoint("LLM")
EMBED_BACKEND, EMBED_URL, EMBED_KEY = _endpoint("EMBED")
DEFAULT_CHAT_MODEL = os.environ.get("DIAG_LLM_MODEL") or _DEFAULTS[CHAT_BACKEND]["chat"]
DEFAULT_EMBED_MODEL = os.environ.get("DIAG_EMBED_MODEL") or _DEFAULTS[EMBED_BACKEND]["embed"]
ALIASES = dict(p.split("=", 1) for p in os.environ.get("DIAG_MODEL_ALIASES", "").split(",") if "=" in p)


def resolve_model(name: str) -> str:
    return ALIASES.get(name, name)


def model_slug(name: str) -> str:
    """File-name-safe model name (cache files, run names)."""
    return name.replace(":", "-").replace("/", "_")


def _post(url: str, payload: dict, key: str = "", timeout: float = 600, retries: int = 6) -> dict:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:   # rate limits / transient server errors: back off and retry
            body = e.read().decode(errors="replace")[:500]
            if e.code in (408, 409, 429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(min(60.0, 2.0 ** attempt))
                continue
            raise RuntimeError(f"{url} -> HTTP {e.code}: {body}") from None
        except urllib.error.URLError:
            if attempt < retries:
                time.sleep(min(60.0, 2.0 ** attempt))
                continue
            raise


_SERVED: dict = {}
_MAX_TOP_LOGPROBS: dict = {}     # per-model cap learned from provider errors


def served_models(kind: str = "chat") -> set[str] | None:
    """Model names the chat / embedding endpoint serves (GET /models or /api/tags); None if unknown."""
    backend, url, key = (CHAT_BACKEND, CHAT_URL, CHAT_KEY) if kind == "chat" else (EMBED_BACKEND, EMBED_URL, EMBED_KEY)
    if (backend, url) not in _SERVED:
        path = "/api/tags" if backend == "ollama" else "/models"
        req = urllib.request.Request(url + path, headers={"Authorization": f"Bearer {key}"} if key else {})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.loads(r.read())
            items = data.get("models") if backend == "ollama" else data.get("data")
            names = {m.get("name") or m.get("id") for m in items or []}
            _SERVED[(backend, url)] = names | {n.removesuffix(":latest") for n in names if n}
        except (urllib.error.URLError, OSError, ValueError):
            _SERVED[(backend, url)] = None
    return _SERVED[(backend, url)]


def serves(model: str, kind: str = "chat") -> bool | None:
    """Whether the endpoint serves `model` (after DIAG_MODEL_ALIASES); None if it cannot be listed."""
    names = served_models(kind)
    return None if names is None else resolve_model(model) in names


def _strict(schema: dict) -> dict:
    """OpenAI strict structured outputs need additionalProperties=false and every property required."""
    s = dict(schema)
    if s.get("type") == "object":
        props = {k: _strict(v) for k, v in s.get("properties", {}).items()}
        s.update(properties=props, required=list(props), additionalProperties=False)
    return s


def chat_json(model: str, messages: list[dict], schema: dict, seed: int = 0, temperature: float = 0.0,
              top_logprobs: int = 5, num_ctx: int = 8192) -> dict:
    """One deterministic structured-output call. Returns dict(content, parsed, tokens, latency_s, ...).
    `tokens` is a list of {token, logprob, top_logprobs: [{token, logprob}]} (empty if the provider
    returns no log-probs). `num_ctx` only applies to Ollama."""
    model = resolve_model(model)
    t0 = time.perf_counter()
    if CHAT_BACKEND == "ollama":
        r = _post(f"{CHAT_URL}/api/chat",
                  dict(model=model, messages=messages, stream=False, format=schema, logprobs=True,
                       top_logprobs=top_logprobs, keep_alive="30m",
                       options=dict(temperature=temperature, seed=seed, num_ctx=num_ctx)))
        content, tokens = r["message"]["content"], r.get("logprobs") or []
        prompt_tokens, output_tokens = r.get("prompt_eval_count"), r.get("eval_count")
    else:
        n_lp = min(top_logprobs, _MAX_TOP_LOGPROBS.get(model, top_logprobs))
        payload = dict(model=model, messages=messages, temperature=temperature, seed=seed,
                       logprobs=True, top_logprobs=n_lp,
                       response_format=dict(type="json_schema",
                                            json_schema=dict(name="answer", schema=_strict(schema), strict=True)))
        try:
            r = _post(f"{CHAT_URL}/chat/completions", payload, key=CHAT_KEY)
        except RuntimeError as e:     # some models cap top_logprobs (e.g. gpt-5.4-nano: 5): remember and retry
            m = re.search(r"top_logprobs'?:? must be less than or equal to (\d+)", str(e))
            if not m:
                raise
            _MAX_TOP_LOGPROBS[model] = payload["top_logprobs"] = int(m.group(1))
            r = _post(f"{CHAT_URL}/chat/completions", payload, key=CHAT_KEY)
        choice = r["choices"][0]
        content = choice["message"].get("content") or ""
        tokens = [dict(token=t["token"], logprob=t["logprob"],
                       top_logprobs=[dict(token=a["token"], logprob=a["logprob"]) for a in t.get("top_logprobs") or []])
                  for t in ((choice.get("logprobs") or {}).get("content") or [])]
        usage = r.get("usage") or {}
        prompt_tokens, output_tokens = usage.get("prompt_tokens"), usage.get("completion_tokens")
    latency = time.perf_counter() - t0
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        parsed = None
    return dict(content=content, parsed=parsed, tokens=tokens, latency_s=latency,
                prompt_tokens=prompt_tokens, output_tokens=output_tokens)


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
    """Embeddings (cloud or Ollama, see module doc) with an sqlite cache keyed by (model, text)."""

    def __init__(self, model: str | None = None, cache: pathlib.Path | None = None):
        self.model = resolve_model(model or DEFAULT_EMBED_MODEL)
        cache = cache or DATASET_DIR / "cache" / "embeddings.sqlite"
        cache.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cache)
        self.db.execute("CREATE TABLE IF NOT EXISTS emb (key TEXT PRIMARY KEY, vec BLOB)")

    def _key(self, text):
        return hashlib.sha1(f"{self.model}\0{text}".encode()).hexdigest()

    def _fetch(self, texts: list[str]) -> list[list[float]]:
        if EMBED_BACKEND == "ollama":
            return _post(f"{EMBED_URL}/api/embed", dict(model=self.model, input=texts, keep_alive="30m"))["embeddings"]
        data = _post(f"{EMBED_URL}/embeddings", dict(model=self.model, input=texts), key=EMBED_KEY)["data"]
        return [d["embedding"] for d in sorted(data, key=lambda d: d["index"])]

    def embed(self, texts: list[str]) -> np.ndarray:
        keys = [self._key(t) for t in texts]
        found = dict(self.db.execute(f"SELECT key, vec FROM emb WHERE key IN ({','.join('?' * len(keys))})", keys))
        missing = [(k, t) for k, t in zip(keys, texts) if k not in found]
        for b in range(0, len(missing), 64):
            batch = missing[b:b + 64]
            for (k, _), v in zip(batch, self._fetch([t for _, t in batch])):
                found[k] = np.asarray(v, np.float32).tobytes()
                self.db.execute("INSERT OR REPLACE INTO emb VALUES (?, ?)", (k, found[k]))
        self.db.commit()
        out = np.stack([np.frombuffer(found[k], np.float32) for k in keys])
        return out / np.linalg.norm(out, axis=1, keepdims=True)
