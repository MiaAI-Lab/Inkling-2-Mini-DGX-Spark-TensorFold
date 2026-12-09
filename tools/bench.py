#!/usr/bin/env python3
"""Shared benchmark helper imported by tools/bench_streams.py (Python standard library only).

Provides the request runner, deterministic prose generator, and prefill/freshness helpers
expected by tools/bench_streams.py. Sends Authorization: Bearer when API_KEY or
TENSORFOLD_API_KEY is set.
"""
import json
import os
import random
import sys
import threading
import time
import urllib.request

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import client as _client  # noqa: E402

API_URL = _client.API_URL
URL = API_URL + "/v1/chat/completions"

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE = {}


def _headers() -> dict:
    h = {"Content-Type": "application/json", "Accept": "application/json"}
    key = os.environ.get("API_KEY") or os.environ.get("TENSORFOLD_API_KEY")
    if key:
        h["Authorization"] = "Bearer " + key
    return h


def _base_url() -> str:
    base = (API_URL or "").rstrip("/")
    if not base and URL.endswith("/v1/chat/completions"):
        base = URL[: -len("/v1/chat/completions")]
    return base[:-3] if base.endswith("/v1") else base


def _model_id() -> str:
    env_model = os.environ.get("MODEL")
    if env_model:
        return env_model
    base = _base_url()
    with _MODEL_LOCK:
        if base in _MODEL_CACHE:
            return _MODEL_CACHE[base]
    req = urllib.request.Request(base + "/v1/models", headers=_headers(), method="GET")
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    mid = data["data"][0]["id"]
    with _MODEL_LOCK:
        _MODEL_CACHE[base] = mid
    return mid


def prose(words: int, seed: int) -> str:
    """Generate ~words words of deterministic plain prose (no digits)."""
    rng = random.Random(seed)
    out = []
    have = 0
    while have < words:
        s = _client.sentence(rng)
        out.append(s)
        have += len(s.split())
    return " ".join(out)


def prefilled(r: dict) -> int:
    """Prompt tokens actually prefilled (prompt minus cached)."""
    return max(1, int(r.get("prompt_tokens") or 0) - int(r.get("cached") or 0))


def check_fresh(runs: list) -> None:
    """Warn on stderr if any prefill run reused a large fraction of the prompt cache."""
    for r in runs:
        pt = int(r.get("prompt_tokens") or 0)
        cached = int(r.get("cached") or 0)
        if pt >= 512 and cached > pt * 0.25:
            print(
                f"bench: warning: prefill prompt was not fresh ({cached}/{pt} tokens cached)",
                file=sys.stderr,
                flush=True,
            )


def run(prompt: str, max_tokens: int = 256, temperature: float = 0.0, timeout: float = 3600) -> dict:
    """Stream one chat completion and return timing/token stats for bench_streams.py."""
    body = {
        "model": _model_id(),
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"reasoning_effort": "none"},
    }
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(URL, data=data, headers=_headers(), method="POST")

    t0 = time.monotonic()
    ttft = None
    usage = {}
    tf = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            if isinstance(chunk.get("tensorfold"), dict):
                tf = chunk["tensorfold"]
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                if ttft is None and (
                    delta.get("content")
                    or delta.get("reasoning")
                    or delta.get("reasoning_content")
                    or delta.get("tool_calls")
                ):
                    ttft = time.monotonic() - t0
    wall = time.monotonic() - t0
    if ttft is None:
        ttft = wall

    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    details = usage.get("prompt_tokens_details")
    cached = 0
    if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
        cached = details["cached_tokens"]
    else:
        for k in ("cached_tokens", "prompt_cache_hit_tokens", "cache_read_input_tokens"):
            if isinstance(usage.get(k), int):
                cached = usage[k]
                break

    prefill_s = tf.get("prefill_seconds")
    if prefill_s is None:
        prefill_s = tf.get("prefill_s")
    prefill_s = float(prefill_s) if isinstance(prefill_s, (int, float)) and prefill_s > 0 else max(ttft, 1e-6)

    decode_tps = tf.get("tokens_per_second")
    decode_tps = float(decode_tps) if isinstance(decode_tps, (int, float)) and decode_tps > 0 else 0.0
    decode_s = max(wall - ttft, 1e-6)

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached": cached,
        "ttft": ttft,
        "prefill_s": prefill_s,
        "decode_s": decode_s,
        "decode_tps": decode_tps,
        "wall_s": wall,
    }
