#!/usr/bin/env python3
"""Minimal zero-dependency 210K stale-reasoning compaction proxy for TensorFold Inkling-2-Mini.

Transparent OpenAI-compatible HTTP proxy (Python 3 stdlib only, zero disk writes) that sits
between an agent harness and `tensorfold-native serve` (default `http://127.0.0.1:8888`) and adds:

1. Live-calibrated, watermark-quantized stale-reasoning & bulky tool-output compaction:
   - Tracks real `usage.prompt_tokens` per conversation to calibrate chars/token accurately.
   - Activates proactively above `CONTEXT_COMPACT_TOKEN_LIMIT` (default `210000`) with a
     hard-overflow threshold (`COMPACT_HARD_OVERFLOW_TOKENS`, default `250000`).
   - Maintains nested monotone watermarks `wm1 >= wm2 >= wm3 >= 0` quantized to
     `COMPACT_STEP` (default `8`) messages so repeated turns send the BIT-EXACT SAME compacted
     prefix (maximizing KV cache reuse) until at least `COMPACT_MIN_YIELD_CHARS` (default
     `24000` chars) of new compactable mass accrues.
   - Preserves `messages[0]`, the first non-empty user message, tool definitions, and the most
     recent 8 messages 100% verbatim.
   - Retries once with tighter compaction or reply-token clamping if upstream returns HTTP 400
     context-length overflow.

2. Block-Verification (Sun et al., ICLR 2025) sampling guardrail (`MIN_P_BV_GUARD=1`):
   - Clients sending `min_p > 0` or `0 < top_p < 1` with `top_k=0` (or `top_k > 64`) silently
     fall off `mini_bv` Block Verification onto the slower keyed race.
   - When `MIN_P_BV_GUARD=1` (default), enforces `top_k = BV_SAFE_TOP_K` (default `64`) and
     emits a one-time warning on stderr so DFlash2 Block Verification stays 100% active.

3. Zero SSD writes:
   - Purely in-memory; never writes prompt caches or request payloads to disk.
"""
from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import os
import re
import socketserver
import sys
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

_COMPACT_LEVEL_SPECS: Dict[int, Tuple[int, int, int, int]] = {
    1: (3000, 1000, 800, 256),  # level 1: bulky tool/user outputs + stale assistant reasoning (>256 chars)
    2: (1200, 400, 300, 0),     # level 2: tighter tool/user outputs + all assistant reasoning
    3: (300, 200, 0, 0),        # level 3: tool calls intact + first 200 chars of tool/user output + all reasoning
}

_CTX_OVERFLOW_RE = re.compile(
    r"maximum context length|context_length_exceeded|prompt is too long|exceeds.*context|past context|max_tokens.*too large",
    re.I,
)
_CTX_MAX_REPLY_RE = re.compile(r"(?:at most|maximum of|remaining)\s+(\d+)\s+tokens", re.I)
_CTX_MAX_LEN_RE = re.compile(r"maximum context length is\s+(\d+)", re.I)
_CTX_PROMPT_TOK_RE = re.compile(r"(\d+)\s+(?:input|prompt)\s+tokens", re.I)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


@dataclass
class ProxyConfig:
    upstream: str = "http://127.0.0.1:8888"
    host: str = "127.0.0.1"
    port: int = 8889
    context_compact: bool = True
    context_window: int = 262144
    compact_token_limit: int = 210000
    compact_hard_overflow_tokens: int = 250000
    compact_ratio: float = 0.92
    compact_step: int = 8
    compact_min_yield_chars: int = 24000
    min_p_bv_guard: bool = True
    bv_safe_top_k: int = 64
    timeout_s: float = 600.0
    quiet: bool = False

    @property
    def effective_compact_token_limit(self) -> int:
        if self.compact_token_limit > 0:
            return min(self.compact_token_limit, self.context_window)
        return int(self.context_window * self.compact_ratio)

    @property
    def effective_hard_overflow_tokens(self) -> int:
        if self.compact_hard_overflow_tokens > 0:
            return max(self.effective_compact_token_limit, self.compact_hard_overflow_tokens)
        return max(self.effective_compact_token_limit, int(self.context_window * 0.95))

    @classmethod
    def from_env(cls) -> "ProxyConfig":
        return cls(
            upstream=os.environ.get("COMPACT_UPSTREAM", "http://127.0.0.1:8888").rstrip("/"),
            host=os.environ.get("COMPACT_HOST", "127.0.0.1"),
            port=_env_int("COMPACT_PORT", 8889),
            context_compact=_env_bool("CONTEXT_COMPACT", True),
            context_window=max(4096, _env_int("COMPACT_CONTEXT_WINDOW", 262144)),
            compact_token_limit=_env_int("CONTEXT_COMPACT_TOKEN_LIMIT", 210000),
            compact_hard_overflow_tokens=_env_int("COMPACT_HARD_OVERFLOW_TOKENS", 250000),
            compact_ratio=_env_float("CONTEXT_COMPACT_RATIO", 0.92),
            compact_step=max(2, _env_int("COMPACT_STEP", 8)),
            compact_min_yield_chars=max(1, _env_int("COMPACT_MIN_YIELD_CHARS", 24000)),
            min_p_bv_guard=_env_bool("MIN_P_BV_GUARD", True),
            bv_safe_top_k=max(1, min(64, _env_int("BV_SAFE_TOP_K", 64))),
            timeout_s=max(10.0, _env_float("COMPACT_TIMEOUT_S", 600.0)),
            quiet=_env_bool("COMPACT_QUIET", False),
        )


def _msg_text(m: Dict[str, Any]) -> str:
    c = m.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(
            p.get("text", "")
            for p in c
            if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str)
        )
    return ""


def _msg_content_len(m: Dict[str, Any]) -> int:
    total = len(_msg_text(m))
    for rk in ("reasoning_content", "reasoning"):
        rv = m.get(rk)
        if isinstance(rv, str):
            total += len(rv)
    tcs = m.get("tool_calls")
    if isinstance(tcs, list):
        for tc in tcs:
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                total += len(str(fn.get("name") or "")) + len(str(fn.get("arguments") or ""))
    return total


def estimate_prompt_chars(body: Dict[str, Any]) -> int:
    total = 0
    msgs = body.get("messages")
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, dict):
                total += _msg_content_len(m) + 16
    tools = body.get("tools")
    if isinstance(tools, list) and tools:
        total += len(json.dumps(tools, separators=(",", ":")))
    return total


def _first_user_msg_idx(msgs: List[Dict[str, Any]]) -> int:
    return next(
        (
            idx
            for idx, m in enumerate(msgs)
            if isinstance(m, dict) and m.get("role") == "user" and bool(_msg_text(m))
        ),
        -1,
    )


def conversation_fingerprint(msgs: List[Dict[str, Any]]) -> str:
    """Stable conversation key from messages[0] + first non-empty user message (invariant under compaction)."""
    h = hashlib.sha256()
    if msgs and isinstance(msgs[0], dict):
        h.update(str(msgs[0].get("role") or "").encode("utf-8"))
        h.update(b"\0")
        h.update(_msg_text(msgs[0])[:4096].encode("utf-8"))
    fu = _first_user_msg_idx(msgs)
    if fu > 0:
        h.update(b"\1")
        h.update(_msg_text(msgs[fu])[:4096].encode("utf-8"))
    return h.hexdigest()[:24]


class WatermarkStore:
    """Thread-safe bounded LRU store for nested monotone compaction watermarks (wm1 >= wm2 >= wm3 >= 0)."""

    def __init__(self, max_entries: int = 512) -> None:
        self._lock = threading.Lock()
        self._max = max(16, int(max_entries))
        self._data: Dict[str, Tuple[int, int, int]] = {}

    def get_levels(self, fp: str) -> Tuple[int, int, int]:
        with self._lock:
            return self._data.get(fp, (0, 0, 0))

    def update_levels(self, fp: str, wm1: int, wm2: int, wm3: int) -> None:
        with self._lock:
            p1, p2, p3 = self._data.get(fp, (0, 0, 0))
            n3 = max(p3, max(0, int(wm3)))
            n2 = max(p2, n3, max(0, int(wm2)))
            n1 = max(p1, n2, max(0, int(wm1)))
            if fp in self._data:
                del self._data[fp]
            self._data[fp] = (n1, n2, n3)
            while len(self._data) > self._max:
                self._data.pop(next(iter(self._data)))


class TokenCalibrator:
    """Live per-conversation chars-per-token calibrator fed from upstream `usage.prompt_tokens`."""

    def __init__(self, default_cpt: float = 3.2, max_entries: int = 512) -> None:
        self._lock = threading.Lock()
        self._default_cpt = float(default_cpt)
        self._max = max(16, int(max_entries))
        self._cpt: Dict[str, float] = {}

    def observe(self, fp: str, chars: int, prompt_tokens: int) -> None:
        if chars <= 0 or prompt_tokens <= 0:
            return
        raw_cpt = max(1.0, min(8.0, float(chars) / float(prompt_tokens)))
        with self._lock:
            prev = self._cpt.get(fp)
            val = raw_cpt if prev is None else (0.5 * prev + 0.5 * raw_cpt)
            if fp in self._cpt:
                del self._cpt[fp]
            self._cpt[fp] = val
            while len(self._cpt) > self._max:
                self._cpt.pop(next(iter(self._cpt)))

    def estimate_tokens(self, fp: str, chars: int) -> Tuple[int, float]:
        with self._lock:
            cpt = self._cpt.get(fp, self._default_cpt)
        return int(chars / max(1.0, cpt)), cpt


class ProxyState:
    def __init__(self, cfg: ProxyConfig) -> None:
        self.cfg = cfg
        self.watermarks = WatermarkStore()
        self.calibrator = TokenCalibrator()
        self._lock = threading.Lock()
        self.metrics: Dict[str, int] = {
            "requests": 0,
            "context_compactions": 0,
            "context_compaction_reuses": 0,
            "context_compaction_pins": 0,
            "bv_guards_applied": 0,
            "overflow_retries": 0,
        }
        self._bv_warned_keys: Set[Tuple[Any, ...]] = set()

    def inc(self, key: str, delta: int = 1) -> None:
        with self._lock:
            self.metrics[key] = self.metrics.get(key, 0) + delta

    def log(self, msg: str) -> None:
        if not self.cfg.quiet:
            print(f"[compact-proxy] {msg}", file=sys.stderr, flush=True)


def _compact_str(s: str, min_len: int = 3000, head: int = 1000, tail: int = 800) -> Tuple[str, int]:
    if len(s) <= min_len:
        return s, 0
    head = max(0, int(head))
    tail = max(0, int(tail))
    removed = len(s) - (head + tail)
    if removed <= 100:
        return s, 0
    marker = f"\n...[compacted {removed} chars to stay within context window]...\n"
    new_s = (s[:head] + marker + s[-tail:]) if tail > 0 else (s[:head] + marker)
    return new_s, max(0, len(s) - len(new_s))


def _compact_single_message(m: Dict[str, Any], level: int) -> Tuple[Dict[str, Any], int]:
    """Deterministically compact a single message at level 1, 2, or 3 without mutating `m`."""
    if not isinstance(m, dict) or level <= 0:
        return m, 0
    min_len, head, tail, reas_min_len = _COMPACT_LEVEL_SPECS.get(min(3, max(1, int(level))), _COMPACT_LEVEL_SPECS[1])
    role = m.get("role")
    if role == "assistant":
        has_reas = any(
            isinstance(m.get(rk), str) and len(m[rk]) > reas_min_len
            for rk in ("reasoning_content", "reasoning")
        )
        if not has_reas:
            return m, 0
        before_len = _msg_content_len(m)
        nm = dict(m)
        has_other_payload = bool(nm.get("tool_calls")) or bool(
            (nm.get("content").strip() if isinstance(nm.get("content"), str) else nm.get("content"))
        )
        changed = False
        for rk in ("reasoning_content", "reasoning"):
            rv = nm.get(rk)
            if isinstance(rv, str) and len(rv) > reas_min_len:
                if has_other_payload:
                    nm.pop(rk, None)
                    changed = True
                else:
                    nc_r, rf = _compact_str(rv, min_len=max(256, reas_min_len), head=100, tail=80)
                    if rf > 0:
                        nm[rk] = nc_r
                        changed = True
        if changed:
            return nm, max(0, before_len - _msg_content_len(nm))
        return m, 0
    if role not in ("tool", "user"):
        return m, 0
    c = m.get("content")
    if isinstance(c, str) and len(c) > min_len:
        nc, freed = _compact_str(c, min_len=min_len, head=head, tail=tail)
        if freed > 0:
            nm = dict(m)
            nm["content"] = nc
            return nm, freed
        return m, 0
    if isinstance(c, list):
        new_parts = None
        msg_freed = 0
        for j, part in enumerate(c):
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                txt = part["text"]
                if len(txt) > min_len:
                    ntxt, freed = _compact_str(txt, min_len=min_len, head=head, tail=tail)
                    if freed > 0:
                        if new_parts is None:
                            new_parts = list(c)
                        np = dict(part)
                        np["text"] = ntxt
                        new_parts[j] = np
                        msg_freed += freed
        if new_parts is not None:
            nm = dict(m)
            nm["content"] = new_parts
            return nm, msg_freed
    return m, 0


def apply_compaction_levels(
    msgs: List[Dict[str, Any]],
    wm1: int,
    wm2: int = 0,
    wm3: int = 0,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Deterministically apply nested monotone watermarks `wm1 >= wm2 >= wm3 >= 0`.

    Preserves messages[0], the first non-empty user message, and the most recent 8 messages verbatim.
    """
    max_eligible = max(1, len(msgs) - 8)
    e1 = min(max(0, int(wm1)), max_eligible)
    e2 = min(max(0, int(wm2)), e1)
    e3 = min(max(0, int(wm3)), e2)
    if e1 <= 1:
        return list(msgs), 0, 0
    first_user_idx = _first_user_msg_idx(msgs)
    cur_msgs = list(msgs)
    freed_total = 0
    compacted_count = 0
    for i in range(1, e1):
        if i == first_user_idx:
            continue
        lvl = 3 if i < e3 else (2 if i < e2 else 1)
        nm, freed = _compact_single_message(cur_msgs[i], lvl)
        if freed > 0:
            cur_msgs[i] = nm
            freed_total += freed
            compacted_count += 1
    return cur_msgs, freed_total, compacted_count


def _quantized_watermarks(min_wm: int, max_eligible: int, step: int = 8, include_tail: bool = False) -> List[int]:
    if max_eligible <= 1:
        return []
    step = max(2, int(step))
    cands: List[int] = []
    w = max(step, ((max(0, min_wm) + step - 1) // step) * step)
    while w <= max_eligible:
        cands.append(w)
        w += step
    if include_tail:
        if (not cands or cands[-1] < max_eligible) and max_eligible >= min_wm:
            cands.append(max_eligible)
    elif not cands and min_wm <= 0 and max_eligible > 1:
        cands.append(max_eligible)
    return cands


def compact_context(
    body: Dict[str, Any],
    state: ProxyState,
    target_free: int = 48000,
    allow_second_pass: bool = True,
    min_yield_chars: Optional[int] = None,
    min_clear_chars: int = 0,
    include_tail: bool = False,
) -> Tuple[Dict[str, Any], int, int]:
    """Advance at most one nested monotone watermark frontier (`wm1 >= wm2 >= wm3`) when yield >= min_yield_chars."""
    if not state.cfg.context_compact or not isinstance(body, dict):
        return body, 0, 0
    msgs = body.get("messages")
    if not isinstance(msgs, list) or len(msgs) <= 9:
        return body, 0, 0

    max_eligible = len(msgs) - 8
    step = max(2, int(state.cfg.compact_step))
    fp = conversation_fingerprint(msgs)
    prev_wm1, prev_wm2, prev_wm3 = state.watermarks.get_levels(fp)
    base_msgs, base_freed, _ = apply_compaction_levels(msgs, prev_wm1, prev_wm2, prev_wm3)
    base_lens = [_msg_content_len(m) for m in base_msgs]
    first_user_idx = _first_user_msg_idx(msgs)

    eff_min_yield = max(1, int(state.cfg.compact_min_yield_chars if min_yield_chars is None else min_yield_chars))
    eff_target_inc = max(eff_min_yield, int(target_free))
    eff_clear_inc = max(eff_min_yield, int(min_clear_chars))

    cur_e1 = min(prev_wm1, max_eligible)
    cur_e2 = min(prev_wm2, cur_e1)
    cur_e3 = min(prev_wm3, cur_e2)

    levels_to_try = [1, 2, 3] if allow_second_pass else [1]
    chosen_wms: Optional[Tuple[int, int, int]] = None
    chosen_inc = 0
    fallback_wms: Optional[Tuple[int, int, int]] = None
    fallback_inc = 0

    for lvl in levels_to_try:
        prev_l = prev_wm1 if lvl == 1 else (prev_wm2 if lvl == 2 else prev_wm3)
        cur_el = cur_e1 if lvl == 1 else (cur_e2 if lvl == 2 else cur_e3)
        start_min = (prev_l + 1) if prev_l > 0 else 0
        cands = _quantized_watermarks(start_min, max_eligible, step=step, include_tail=include_tail)
        if not cands:
            continue

        scan_start = max(1, cur_el)
        max_cand = cands[-1]
        running_inc = 0
        best_cand = 0
        best_inc = 0
        cand_idx = 0
        for i in range(scan_start, max_cand):
            if i != first_user_idx:
                nm, _ = _compact_single_message(msgs[i], lvl)
                running_inc += max(0, base_lens[i] - _msg_content_len(nm))
            next_pos = i + 1
            while cand_idx < len(cands) and cands[cand_idx] <= next_pos:
                if running_inc > best_inc:
                    best_inc = running_inc
                    best_cand = cands[cand_idx]
                cand_idx += 1
                if best_inc >= eff_target_inc:
                    break
            if best_inc >= eff_target_inc:
                break
        while cand_idx < len(cands) and best_inc < eff_target_inc:
            if running_inc > best_inc:
                best_inc = running_inc
                best_cand = cands[cand_idx]
            cand_idx += 1

        if best_cand <= 0 or best_inc < eff_min_yield:
            continue

        if lvl == 1:
            cand_wms = (max(prev_wm1, best_cand), prev_wm2, prev_wm3)
        elif lvl == 2:
            cand_wms = (max(prev_wm1, best_cand), max(prev_wm2, best_cand), prev_wm3)
        else:
            n2 = max(prev_wm2, best_cand)
            cand_wms = (max(prev_wm1, n2), n2, max(prev_wm3, best_cand))

        if best_inc >= eff_clear_inc:
            chosen_wms = cand_wms
            chosen_inc = best_inc
            break
        if best_inc > fallback_inc:
            fallback_wms = cand_wms
            fallback_inc = best_inc

    if chosen_wms is None:
        chosen_wms = fallback_wms
        chosen_inc = fallback_inc
    if chosen_wms is None or chosen_inc < eff_min_yield:
        return body, 0, 0

    new_wm1, new_wm2, new_wm3 = chosen_wms
    chosen_msgs, chosen_freed, chosen_count = apply_compaction_levels(msgs, new_wm1, new_wm2, new_wm3)
    if chosen_freed <= base_freed:
        return body, 0, 0

    state.watermarks.update_levels(fp, new_wm1, new_wm2, new_wm3)
    out = dict(body)
    out["messages"] = chosen_msgs
    state.inc("context_compactions", 1)
    state.log(
        f"context-compact: freed {chosen_freed} chars (+{chosen_freed - base_freed} inc) "
        f"across {chosen_count} old messages (watermarks=({new_wm1},{new_wm2},{new_wm3}))"
    )
    return out, chosen_freed, chosen_count


def maybe_compact_proactive(body: Dict[str, Any], state: ProxyState) -> Tuple[Dict[str, Any], bool]:
    """Proactively compact above `effective_compact_token_limit` (default 210K) with pinned KV watermarks."""
    if not state.cfg.context_compact or not isinstance(body, dict):
        return body, False
    msgs = body.get("messages")
    if not isinstance(msgs, list) or len(msgs) <= 9:
        return body, False

    tok_limit = state.cfg.effective_compact_token_limit
    hard_limit = state.cfg.effective_hard_overflow_tokens
    est_chars = estimate_prompt_chars(body)
    fp = conversation_fingerprint(msgs)
    prev_wm1, prev_wm2, prev_wm3 = state.watermarks.get_levels(fp)

    if prev_wm1 == 0:
        est_toks, eff_cpt = state.calibrator.estimate_tokens(fp, est_chars)
        if est_toks <= tok_limit:
            return body, False
        char_limit = int(tok_limit * eff_cpt)
        over_chars = max(0, max(est_chars - char_limit, int((est_toks - tok_limit) * eff_cpt)))
        near_hard = est_toks >= hard_limit
        min_yield = 1 if near_hard else state.cfg.compact_min_yield_chars
        compacted, freed, _ = compact_context(
            body,
            state,
            target_free=max(48000, over_chars + 48000),
            allow_second_pass=True,
            min_yield_chars=min_yield,
            min_clear_chars=over_chars,
            include_tail=near_hard,
        )
        if freed > 0:
            return compacted, True
        state.inc("context_compaction_pins", 1)
        return body, False

    reused_msgs, freed, _ = apply_compaction_levels(msgs, prev_wm1, prev_wm2, prev_wm3)
    reused_chars = max(0, est_chars - freed)
    est_toks_after, eff_cpt = state.calibrator.estimate_tokens(fp, reused_chars)
    if est_toks_after <= tok_limit:
        if freed > 0:
            out = dict(body)
            out["messages"] = reused_msgs
            state.inc("context_compaction_reuses", 1)
            return out, True
        return body, False

    over_chars = max(0, int((est_toks_after - tok_limit) * eff_cpt))
    near_hard = est_toks_after >= hard_limit
    min_yield = 1 if near_hard else state.cfg.compact_min_yield_chars
    compacted, adv_freed, _ = compact_context(
        body,
        state,
        target_free=max(48000, over_chars + 48000),
        allow_second_pass=True,
        min_yield_chars=min_yield,
        min_clear_chars=over_chars,
        include_tail=near_hard,
    )
    if adv_freed > 0:
        return compacted, True

    state.inc("context_compaction_pins", 1)
    if freed > 0:
        out = dict(body)
        out["messages"] = reused_msgs
        state.inc("context_compaction_reuses", 1)
        return out, True
    return body, False


def guard_bv_sampling(req: Dict[str, Any], state: ProxyState) -> bool:
    """Keep Inkling-2 DFlash2 Block Verification active when clients pass `min_p > 0` or `0 < top_p < 1`."""
    try:
        eff_min_p = float(req.get("min_p") or 0.0)
    except (TypeError, ValueError):
        eff_min_p = 0.0
    try:
        eff_top_p = float(req["top_p"]) if req.get("top_p") is not None else 1.0
    except (TypeError, ValueError):
        eff_top_p = 1.0

    if not ((eff_min_p > 0.0) or (0.0 < eff_top_p < 1.0)):
        return False

    try:
        eff_top_k = int(req.get("top_k") or 0)
    except (TypeError, ValueError):
        eff_top_k = 0
    if 1 <= eff_top_k <= 64:
        return False

    safe_k = max(1, min(64, int(state.cfg.bv_safe_top_k)))
    guard_on = bool(state.cfg.min_p_bv_guard)
    warn_key = (round(eff_min_p, 4), round(eff_top_p, 4), eff_top_k, guard_on, safe_k)
    if guard_on:
        req["top_k"] = safe_k
        state.inc("bv_guards_applied", 1)
        if warn_key not in state._bv_warned_keys:
            state._bv_warned_keys.add(warn_key)
            state.log(
                f"WARNING: min_p={eff_min_p} / top_p={eff_top_p} with top_k={eff_top_k} "
                f"would silently disable Inkling-2 DFlash2 Block Verification (mini_bv requires top_k in 1..64); "
                f"enforcing top_k={safe_k} (set MIN_P_BV_GUARD=0 to disable)."
            )
        return True
    if warn_key not in state._bv_warned_keys:
        state._bv_warned_keys.add(warn_key)
        state.log(
            f"WARNING: min_p={eff_min_p} / top_p={eff_top_p} with top_k={eff_top_k} "
            f"DISABLES Inkling-2 DFlash2 Block Verification because MIN_P_BV_GUARD=0."
        )
    return False


def _first_match_int(pattern: re.Pattern[str], text: str) -> Optional[int]:
    m = pattern.search(text or "")
    if not m:
        return None
    for g in m.groups():
        if g is not None:
            try:
                return int(g)
            except ValueError:
                pass
    return None


def clamp_reply_tokens_from_400(body: Dict[str, Any], raw_text: str) -> Optional[Dict[str, Any]]:
    avail = _first_match_int(_CTX_MAX_REPLY_RE, raw_text)
    if avail is None:
        max_len = _first_match_int(_CTX_MAX_LEN_RE, raw_text)
        ptok = _first_match_int(_CTX_PROMPT_TOK_RE, raw_text)
        if max_len is not None and ptok is not None and max_len > ptok:
            avail = max_len - ptok
    if avail is None or avail < 64:
        return None
    cur_mt = int(body.get("max_tokens") or body.get("max_completion_tokens") or 0)
    if cur_mt > 0 and cur_mt <= avail:
        return None
    out = dict(body)
    if "max_completion_tokens" in out:
        out["max_completion_tokens"] = avail
    else:
        out["max_tokens"] = avail
    return out


def make_handler(state: ProxyState):
    class CompactProxyHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _forward_headers(self) -> Dict[str, str]:
            out: Dict[str, str] = {}
            for k, v in self.headers.items():
                kl = k.lower()
                if kl in ("host", "content-length", "connection", "transfer-encoding"):
                    continue
                out[k] = v
            return out

        def _forward_raw(self, method: str, path: str, data: Optional[bytes]) -> Tuple[int, Dict[str, str], bytes]:
            url = state.cfg.upstream + path
            headers = self._forward_headers()
            if data is not None:
                headers["Content-Type"] = headers.get("Content-Type", "application/json")
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=state.cfg.timeout_s) as resp:
                    return resp.status, dict(resp.headers.items()), resp.read()
            except urllib.error.HTTPError as e:
                return e.code, dict(e.headers.items()), e.read()

        def _relay_response(self, status: int, headers: Dict[str, str], body_bytes: bytes) -> None:
            self.send_response(status)
            for k, v in headers.items():
                if k.lower() in ("transfer-encoding", "connection", "content-length"):
                    continue
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body_bytes)))
            self.end_headers()
            self.wfile.write(body_bytes)

        def do_GET(self) -> None:
            if self.path == "/healthz":
                self._send_json(200, {"status": "ok", "metrics": state.metrics})
                return
            status, headers, raw = self._forward_raw("GET", self.path, None)
            self._relay_response(status, headers, raw)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            raw_in = self.rfile.read(length) if length > 0 else b""
            if self.path.rstrip("/") != "/v1/chat/completions":
                status, headers, raw = self._forward_raw("POST", self.path, raw_in)
                self._relay_response(status, headers, raw)
                return

            try:
                body = json.loads(raw_in.decode("utf-8"))
            except Exception:
                status, headers, raw = self._forward_raw("POST", self.path, raw_in)
                self._relay_response(status, headers, raw)
                return

            state.inc("requests", 1)
            body, _ = maybe_compact_proactive(body, state)
            guard_bv_sampling(body, state)
            sent_chars = estimate_prompt_chars(body)
            msgs = body.get("messages") if isinstance(body.get("messages"), list) else []
            fp = conversation_fingerprint(msgs) if msgs else ""

            if body.get("stream"):
                self._stream_chat(body, fp, sent_chars)
                return

            status, headers, raw_out = self._forward_raw("POST", self.path, json.dumps(body).encode("utf-8"))
            if status == 400 and _CTX_OVERFLOW_RE.search(raw_out.decode("utf-8", errors="ignore")):
                err_txt = raw_out.decode("utf-8", errors="ignore")
                retried, freed, _ = compact_context(body, state, target_free=96000, allow_second_pass=True, min_yield_chars=1, include_tail=True)
                if freed == 0:
                    clamped = clamp_reply_tokens_from_400(body, err_txt)
                    if clamped is not None:
                        retried = clamped
                if retried is not body:
                    state.inc("overflow_retries", 1)
                    sent_chars = estimate_prompt_chars(retried)
                    status, headers, raw_out = self._forward_raw("POST", self.path, json.dumps(retried).encode("utf-8"))

            if status == 200 and fp:
                try:
                    resp_obj = json.loads(raw_out.decode("utf-8"))
                    ptok = int((resp_obj.get("usage") or {}).get("prompt_tokens") or 0)
                    if ptok > 0:
                        state.calibrator.observe(fp, sent_chars, ptok)
                except Exception:
                    pass
            self._relay_response(status, headers, raw_out)

        def _stream_chat(self, body: Dict[str, Any], fp: str, sent_chars: int) -> None:
            url = state.cfg.upstream + self.path
            headers = self._forward_headers()
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=state.cfg.timeout_s) as resp:
                    self.send_response(resp.status)
                    for k, v in resp.headers.items():
                        if k.lower() in ("transfer-encoding", "connection", "content-length"):
                            continue
                        self.send_header(k, v)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for line in resp:
                        self.wfile.write(line)
                        self.wfile.flush()
                        if fp and line.startswith(b"data: ") and b"prompt_tokens" in line:
                            try:
                                chunk = json.loads(line[6:].decode("utf-8"))
                                ptok = int((chunk.get("usage") or {}).get("prompt_tokens") or 0)
                                if ptok > 0:
                                    state.calibrator.observe(fp, sent_chars, ptok)
                            except Exception:
                                pass
            except urllib.error.HTTPError as e:
                self._relay_response(e.code, dict(e.headers.items()), e.read())

    return CompactProxyHandler


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> int:
    cfg = ProxyConfig.from_env()
    parser = argparse.ArgumentParser(description="Minimal 210K stale-reasoning compaction proxy for TensorFold")
    parser.add_argument("--upstream", default=cfg.upstream)
    parser.add_argument("--host", default=cfg.host)
    parser.add_argument("--port", type=int, default=cfg.port)
    parser.add_argument("--token-limit", type=int, default=cfg.compact_token_limit)
    args = parser.parse_args()
    cfg.upstream = args.upstream.rstrip("/")
    cfg.host = args.host
    cfg.port = args.port
    cfg.compact_token_limit = args.token_limit

    state = ProxyState(cfg)
    srv = ThreadingHTTPServer((cfg.host, cfg.port), make_handler(state))
    state.log(
        f"listening on http://{cfg.host}:{cfg.port} -> {cfg.upstream} "
        f"(limit={cfg.effective_compact_token_limit} tok, min_yield={cfg.compact_min_yield_chars} chars, "
        f"bv_guard={'ON' if cfg.min_p_bv_guard else 'OFF'} top_k={cfg.bv_safe_top_k}, 0 B SSD writes)"
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
