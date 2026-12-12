#!/usr/bin/env python3
"""Standalone 4-Config T=0 Numerics KL Verification Harness for TensorFold.

Measures logit-distribution sensitivity (first-token KL divergence in nats + 16-token
greedy prefix match) across precision / lossy-speed configurations against an all-BF16
reference (`R`), with zero external dependencies and zero benchmark-specific tuning:

  R      : Reference — --kv-cache bf16, exact BF16 attn, exact experts
  A      : Verified 39/51 default — --kv-cache fp8, FULL_KV_BF16=0, RING_KV_BF16=0,
           ATTN_FP8=0, ATTN_FP8_TC=0, PREFILL_TC=0
  B_ring : A + TF_INKLING2_RING_KV_BF16=1 (+86 MB/slot for 40 sliding rings)
  B_full : A + TF_INKLING2_FULL_KV_BF16=1 (+4.16 GB/slot for 8 global caches)
  C      : Opt-in lossy speed profile — ATTN_FP8=1, ATTN_FP8_TC=1, PREFILL_TC=1
  C_4o6  : C + TF_INKLING2_PREFILL_TC_FOUROVERSIX=1 (checkpoint `fouroversix_mae`)

Verdict thresholds (KL Numerics Verification Gate):
  EQUIVALENT       : median first-token KL < 1e-3 nats AND >= 10/12 (83.3%) 16-token match
  MATERIALLY_LOSSY : median first-token KL > 1e-2 nats OR  <=  6/12 (50.0%) 16-token match
  BORDERLINE       : between thresholds -> run Stratified-15 before promoting as default

Usage:
  # Offline self-test (verifies KL math, tail smoothing, and verdict thresholds):
  python3 tools/verify_numerics_kl.py self-test

  # Capture T=0 logprobs from a running endpoint (run with --no-drafts for exact target):
  python3 tools/verify_numerics_kl.py capture \\
      --base-url http://127.0.0.1:8889/v1 --model Inkling-2-Mini-Derisked \\
      --label R --out /tmp/kl_R.json --prompts-jsonl /path/to/prompts_100k.jsonl

  # Compare candidate captures against reference R:
  python3 tools/verify_numerics_kl.py compare \\
      --ref /tmp/kl_R.json --cand /tmp/kl_A.json /tmp/kl_B_ring.json /tmp/kl_C.json

  # Print ready-to-run 1-command G4 / RTX 5090 4-config KL gate recipe:
  python3 tools/verify_numerics_kl.py matrix-cmd --gpu g4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from typing import Any

# Built-in deterministic zero-benchmax sanity prompts (12 diverse domains) used ONLY when
# --prompts-jsonl is omitted (for quick local/Metal smoke parity; for the full G4/5090
# kill test, pass --prompts-jsonl with 12 saved >=100K-token requests).
BUILTIN_SANITY_PROMPTS: list[dict[str, Any]] = [
    {"id": "p01_arith", "messages": [{"role": "user", "content": "Compute 137 * 29 + 418 and explain each step concisely."}]},
    {"id": "p02_alg", "messages": [{"role": "user", "content": "Write an O(n log n) Python function to count inversions in a list of integers."}]},
    {"id": "p03_sql", "messages": [{"role": "user", "content": "Write a PostgreSQL query to compute a 7-day rolling average of daily revenue per store."}]},
    {"id": "p04_sys", "messages": [{"role": "user", "content": "Explain the difference between futex wait queues and spinlocks under high core contention."}]},
    {"id": "p05_dbg", "messages": [{"role": "user", "content": "A Go HTTP server leaks goroutines when clients disconnect mid-stream. List the top 3 causes and fixes."}]},
    {"id": "p06_math", "messages": [{"role": "user", "content": "Prove that the sum of the first n odd positive integers equals n^2."}]},
    {"id": "p07_net", "messages": [{"role": "user", "content": "Why does TCP slow start double cwnd each RTT, and what triggers transition to congestion avoidance?"}]},
    {"id": "p08_fp", "messages": [{"role": "user", "content": "Compare UE4M3 and E2M1 floating-point representations: bit layout, dynamic range, and max finite value."}]},
    {"id": "p09_rust", "messages": [{"role": "user", "content": "Show how Pin<Box<T>> prevents moving a self-referential struct in Rust."}]},
    {"id": "p10_comp", "messages": [{"role": "user", "content": "Contrast SSA phi-node placement via dominance frontiers with Braun's single-pass SSA construction."}]},
    {"id": "p11_sec", "messages": [{"role": "user", "content": "Why must HMAC verification use constant-time comparison rather than short-circuiting byte equality?"}]},
    {"id": "p12_git", "messages": [{"role": "user", "content": "Explain what git worktree shares with the main repository and what remains isolated per worktree."}]},
]

CONFIG_PRESETS: dict[str, dict[str, Any]] = {
    "R": {
        "desc": "All-BF16 reference (--kv-cache bf16, exact attn, exact experts)",
        "kv_cache": "bf16",
        "env": {
            "TF_INKLING2_FULL_KV_BF16": "0",
            "TF_INKLING2_RING_KV_BF16": "0",
            "TF_INKLING2_ATTN_FP8": "0",
            "TF_INKLING2_ATTN_FP8_TC": "0",
            "TF_INKLING2_PREFILL_TC": "0",
            "TF_INKLING2_PREFILL_TC_FOUROVERSIX": "0",
        },
    },
    "A": {
        "desc": "Verified 39/51 exact default (--kv-cache fp8, exact attn, exact experts)",
        "kv_cache": "fp8",
        "env": {
            "TF_INKLING2_FULL_KV_BF16": "0",
            "TF_INKLING2_RING_KV_BF16": "0",
            "TF_INKLING2_ATTN_FP8": "0",
            "TF_INKLING2_ATTN_FP8_TC": "0",
            "TF_INKLING2_PREFILL_TC": "0",
            "TF_INKLING2_PREFILL_TC_FOUROVERSIX": "0",
        },
    },
    "B_ring": {
        "desc": "A + BF16 sliding rings (+86 MB/slot with PROMPT_RING=1)",
        "kv_cache": "fp8",
        "env": {
            "TF_INKLING2_FULL_KV_BF16": "0",
            "TF_INKLING2_RING_KV_BF16": "1",
            "TF_INKLING2_ATTN_FP8": "0",
            "TF_INKLING2_ATTN_FP8_TC": "0",
            "TF_INKLING2_PREFILL_TC": "0",
            "TF_INKLING2_PREFILL_TC_FOUROVERSIX": "0",
        },
    },
    "B_full": {
        "desc": "A + BF16 full-attention KV (+4.16 GB/slot at 262K)",
        "kv_cache": "fp8",
        "env": {
            "TF_INKLING2_FULL_KV_BF16": "1",
            "TF_INKLING2_RING_KV_BF16": "0",
            "TF_INKLING2_ATTN_FP8": "0",
            "TF_INKLING2_ATTN_FP8_TC": "0",
            "TF_INKLING2_PREFILL_TC": "0",
            "TF_INKLING2_PREFILL_TC_FOUROVERSIX": "0",
        },
    },
    "C": {
        "desc": "Opt-in lossy speed profile (ATTN_FP8 + ATTN_FP8_TC + PREFILL_TC amax/6)",
        "kv_cache": "fp8",
        "env": {
            "TF_INKLING2_FULL_KV_BF16": "0",
            "TF_INKLING2_RING_KV_BF16": "0",
            "TF_INKLING2_ATTN_FP8": "1",
            "TF_INKLING2_ATTN_FP8_TC": "1",
            "TF_INKLING2_PREFILL_TC": "1",
            "TF_INKLING2_PREFILL_TC_FOUROVERSIX": "0",
        },
    },
    "C_4o6": {
        "desc": "C + checkpoint-declared fouroversix_mae block scaling",
        "kv_cache": "fp8",
        "env": {
            "TF_INKLING2_FULL_KV_BF16": "0",
            "TF_INKLING2_RING_KV_BF16": "0",
            "TF_INKLING2_ATTN_FP8": "1",
            "TF_INKLING2_ATTN_FP8_TC": "1",
            "TF_INKLING2_PREFILL_TC": "1",
            "TF_INKLING2_PREFILL_TC_FOUROVERSIX": "1",
        },
    },
}


def topk_kl_nats(
    ref_top: dict[str, float],
    cand_top: dict[str, float],
    eps: float = 1e-12,
) -> float:
    """Compute forward KL divergence D_KL(P_ref || P_cand) in nats from top-k logprob dicts.

    Both dictionaries map token string -> log_prob (natural log). Any probability mass outside
    each top-k list is folded into an explicit `<OTHER>` tail bucket (bounded below by `eps`)
    so both distributions form proper probability simplices and D_KL >= 0 always holds.
    Tokens present in `ref_top` but missing from `cand_top` receive a conservative upper-bound
    fallback probability equal to min(cand_tail / missing_count, min_cand_prob).
    """
    if not ref_top or not cand_top:
        return float("nan")

    ref_probs = {tok: max(math.exp(lp), 0.0) for tok, lp in ref_top.items()}
    cand_probs = {tok: max(math.exp(lp), 0.0) for tok, lp in cand_top.items()}

    # Clamp sums to <= 1.0 in case of tiny float rounding overshoot in server logprobs.
    ref_sum = sum(ref_probs.values())
    if ref_sum > 1.0:
        ref_probs = {k: v / ref_sum for k, v in ref_probs.items()}
        ref_sum = 1.0
    cand_sum = sum(cand_probs.values())
    if cand_sum > 1.0:
        cand_probs = {k: v / cand_sum for k, v in cand_probs.items()}
        cand_sum = 1.0

    ref_tail = max(1.0 - ref_sum, 0.0)
    cand_tail = max(1.0 - cand_sum, 0.0)

    # Identify reference tokens absent from candidate's top-k support.
    missing = [tok for tok in ref_probs if tok not in cand_probs]
    min_cand = min(cand_probs.values()) if cand_probs else eps

    # Allocate candidate probability mass for missing ref tokens out of cand_tail.
    if missing:
        per_missing = min(cand_tail / (len(missing) + 1), min_cand)
        per_missing = max(per_missing, eps)
        rem_cand_tail = max(cand_tail - per_missing * len(missing), eps)
    else:
        per_missing = eps
        rem_cand_tail = max(cand_tail, eps)

    # Renormalize candidate over (union of ref_probs keys + residual tail) to guarantee exact D_KL >= 0.
    q_map: dict[str, float] = {}
    for tok in ref_probs:
        q_map[tok] = cand_probs.get(tok, per_missing)
    q_tail = rem_cand_tail
    # Account for extra candidate-only tokens inside q_tail mass so total mass matches 1.0.
    extra_cand = sum(v for tok, v in cand_probs.items() if tok not in ref_probs)
    q_tail_total = max(q_tail + extra_cand, eps)

    z_q = sum(q_map.values()) + q_tail_total
    kl = 0.0
    for tok, p in ref_probs.items():
        if p <= 0.0:
            continue
        q = max(q_map[tok] / z_q, eps)
        kl += p * math.log(p / q)
    if ref_tail > 0.0:
        q = max(q_tail_total / z_q, eps)
        kl += ref_tail * math.log(ref_tail / q)
    return max(kl, 0.0)


def prefix_match_len(a: list[str], b: list[str]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def classify_verdict(
    median_first_kl: float,
    prefix16_matched: int,
    total_prompts: int,
) -> str:
    """Apply KL Numerics Verification Gate classification."""
    if total_prompts <= 0 or math.isnan(median_first_kl):
        return "INSUFFICIENT_DATA"
    match_ratio = prefix16_matched / total_prompts
    if median_first_kl < 1e-3 and match_ratio >= (10.0 / 12.0 - 1e-9):
        return "EQUIVALENT"
    if median_first_kl > 1e-2 or match_ratio <= (6.0 / 12.0 + 1e-9):
        return "MATERIALLY_LOSSY"
    return "BORDERLINE"


def _extract_token_steps(choice: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract normalized per-token {token, logprob, top_logprobs} from OpenAI choice."""
    lp_obj = choice.get("logprobs") or {}
    content_lp = lp_obj.get("content") or []
    steps: list[dict[str, Any]] = []
    for item in content_lp:
        tok = item.get("token", "")
        lp = item.get("logprob")
        top_map: dict[str, float] = {}
        for entry in item.get("top_logprobs") or []:
            t = entry.get("token")
            v = entry.get("logprob")
            if t is not None and v is not None and math.isfinite(float(v)):
                top_map[str(t)] = float(v)
        if tok not in top_map and lp is not None and math.isfinite(float(lp)):
            top_map[str(tok)] = float(lp)
        steps.append({"token": str(tok), "logprob": float(lp) if lp is not None else None, "top": top_map})
    return steps


def _http_post_json(url: str, payload: dict[str, Any], api_key: str, timeout: float) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def load_prompts(path: str | None, max_prompts: int) -> list[dict[str, Any]]:
    if not path:
        return BUILTIN_SANITY_PROMPTS[:max_prompts]
    prompts: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            pid = str(obj.get("id") or f"prompt_{idx:03d}")
            msgs = obj.get("messages")
            if not msgs and "prompt" in obj:
                msgs = [{"role": "user", "content": str(obj["prompt"])}]
            if not msgs:
                raise ValueError(f"Line {idx + 1} in {path} missing 'messages' or 'prompt'")
            prompts.append({"id": pid, "messages": msgs})
            if len(prompts) >= max_prompts:
                break
    if not prompts:
        raise ValueError(f"No prompts loaded from {path}")
    return prompts


def cmd_capture(args: argparse.Namespace) -> int:
    prompts = load_prompts(args.prompts_jsonl, args.max_prompts)
    url = args.base_url.rstrip("/") + "/chat/completions"
    api_key = args.api_key or os.environ.get("TENSORFOLD_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""

    records: list[dict[str, Any]] = []
    t_start = time.monotonic()
    for i, item in enumerate(prompts, 1):
        payload: dict[str, Any] = {
            "model": args.model,
            "messages": item["messages"],
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": args.max_tokens,
            "logprobs": True,
            "top_logprobs": args.top_logprobs,
        }
        if args.reasoning_effort:
            payload["chat_template_kwargs"] = {"reasoning_effort": args.reasoning_effort}
        t0 = time.monotonic()
        resp = _http_post_json(url, payload, api_key, args.timeout)
        dt = time.monotonic() - t0
        choice = resp["choices"][0]
        msg = choice.get("message") or {}
        content = (msg.get("content") or "")
        reasoning = (msg.get("reasoning") or msg.get("reasoning_content") or "")
        steps = _extract_token_steps(choice)
        usage = resp.get("usage") or {}
        text_sha = hashlib.sha256((reasoning + "\n---\n" + content).encode("utf-8")).hexdigest()[:16]
        records.append({
            "id": item["id"],
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "elapsed_s": round(dt, 3),
            "finish_reason": choice.get("finish_reason"),
            "text_sha16": text_sha,
            "content_preview": content[:120],
            "steps": steps,
        })
        print(
            f"[{args.label}] {i:2d}/{len(prompts)} {item['id']:<18s} "
            f"ptok={usage.get('prompt_tokens')} ctok={usage.get('completion_tokens')} "
            f"steps_lp={len(steps)} sha={text_sha} ({dt:.2f}s)",
            flush=True,
        )

    out_doc = {
        "schema": "tensorfold.numerics_kl.v1",
        "label": args.label,
        "model": args.model,
        "base_url": args.base_url,
        "max_tokens": args.max_tokens,
        "top_logprobs": args.top_logprobs,
        "reasoning_effort": args.reasoning_effort,
        "captured_at_unix": int(time.time()),
        "total_elapsed_s": round(time.monotonic() - t_start, 2),
        "records": records,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out_doc, fh, indent=2)
    print(f"Saved {len(records)} captures -> {args.out}")
    return 0


def compare_captures(ref_doc: dict[str, Any], cand_doc: dict[str, Any], prefix_k: int = 16) -> dict[str, Any]:
    ref_by_id = {r["id"]: r for r in ref_doc["records"]}
    cand_by_id = {r["id"]: r for r in cand_doc["records"]}
    shared_ids = [r["id"] for r in ref_doc["records"] if r["id"] in cand_by_id]

    first_kls: list[float] = []
    prefix_kls: list[float] = []
    p16_matches = 0
    full_sha_matches = 0
    per_prompt: list[dict[str, Any]] = []

    for pid in shared_ids:
        rr = ref_by_id[pid]
        cc = cand_by_id[pid]
        r_steps = rr.get("steps") or []
        c_steps = cc.get("steps") or []
        r_toks = [s["token"] for s in r_steps]
        c_toks = [s["token"] for s in c_steps]

        kl0 = topk_kl_nats(r_steps[0]["top"], c_steps[0]["top"]) if (r_steps and c_steps) else float("nan")
        if not math.isnan(kl0):
            first_kls.append(kl0)

        match_len = prefix_match_len(r_toks, c_toks)
        req_k = min(prefix_k, len(r_toks), len(c_toks))
        p16_ok = (match_len >= req_k and req_k > 0) or (
            not r_steps and not c_steps and rr.get("text_sha16") == cc.get("text_sha16")
        )
        if p16_ok:
            p16_matches += 1
        if rr.get("text_sha16") == cc.get("text_sha16"):
            full_sha_matches += 1

        step_kls = []
        for idx in range(min(match_len + 1, len(r_steps), len(c_steps))):
            k_i = topk_kl_nats(r_steps[idx]["top"], c_steps[idx]["top"])
            if not math.isnan(k_i):
                step_kls.append(k_i)
        mean_step_kl = statistics.mean(step_kls) if step_kls else float("nan")
        if not math.isnan(mean_step_kl):
            prefix_kls.append(mean_step_kl)

        per_prompt.append({
            "id": pid,
            "first_kl_nats": kl0,
            "mean_matched_kl_nats": mean_step_kl,
            "prefix_match_len": match_len,
            "p16_ok": p16_ok,
            "full_sha_match": rr.get("text_sha16") == cc.get("text_sha16"),
        })

    med_kl0 = statistics.median(first_kls) if first_kls else float("nan")
    max_kl0 = max(first_kls) if first_kls else float("nan")
    med_prefix_kl = statistics.median(prefix_kls) if prefix_kls else float("nan")
    verdict = classify_verdict(med_kl0, p16_matches, len(shared_ids))

    return {
        "ref_label": ref_doc.get("label", "R"),
        "cand_label": cand_doc.get("label", "cand"),
        "n_prompts": len(shared_ids),
        "median_first_kl_nats": med_kl0,
        "max_first_kl_nats": max_kl0,
        "median_prefix_kl_nats": med_prefix_kl,
        "prefix16_matched": p16_matches,
        "full_sha_matched": full_sha_matches,
        "verdict": verdict,
        "per_prompt": per_prompt,
    }


def cmd_compare(args: argparse.Namespace) -> int:
    with open(args.ref, encoding="utf-8") as fh:
        ref_doc = json.load(fh)
    print(f"Reference: {ref_doc.get('label')} ({len(ref_doc['records'])} prompts) from {args.ref}\n")
    print(f"{'Candidate':<12s} | {'Med KL0 (nats)':>14s} | {'Max KL0 (nats)':>14s} | {'P16 Match':>10s} | {'Full SHA':>9s} | Verdict")
    print("-" * 82)
    summaries = []
    for path in args.cand:
        with open(path, encoding="utf-8") as fh:
            cand_doc = json.load(fh)
        res = compare_captures(ref_doc, cand_doc, prefix_k=args.prefix_k)
        summaries.append(res)
        print(
            f"{res['cand_label']:<12s} | {res['median_first_kl_nats']:14.6e} | "
            f"{res['max_first_kl_nats']:14.6e} | "
            f"{res['prefix16_matched']:4d}/{res['n_prompts']:<5d} | "
            f"{res['full_sha_matched']:3d}/{res['n_prompts']:<5d} | {res['verdict']}"
        )
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(summaries, fh, indent=2)
        print(f"\nWrote comparison JSON -> {args.json_out}")
    return 0


def cmd_matrix_cmd(args: argparse.Namespace) -> int:
    port = args.port
    model = args.model
    prompts = args.prompts_jsonl
    print(f"# === TensorFold 4-Config (+ BF16 rings / fouroversix_mae) T=0 Numerics KL Gate ({args.gpu.upper()}, --no-drafts) ===")
    print(f"# Target endpoint: http://127.0.0.1:{port}/v1  (model: {model})")
    print(f"# Prompts JSONL  : {prompts}  (12 saved >=100K-token requests recommended)\n")
    for cfg_name in ("R", "A", "B_ring", "B_full", "C", "C_4o6"):
        cfg = CONFIG_PRESETS[cfg_name]
        env_str = " ".join(f"{k}={v}" for k, v in cfg["env"].items())
        print(f"# [{cfg_name}] {cfg['desc']}")
        print(
            f"{env_str} tensorfold-native serve \"$MODEL_DIR\" --name {model} --host 127.0.0.1 --port {port} "
            f"--context 262144 --parallel 1 --max-tokens 65536 --kv-cache {cfg['kv_cache']} --no-drafts"
        )
        print(
            f"python3 tools/verify_numerics_kl.py capture --base-url http://127.0.0.1:{port}/v1 "
            f"--model {model} --label {cfg_name} --prompts-jsonl {prompts} --out /tmp/kl_{cfg_name}.json\n"
        )
    print("# Compare all candidates against all-BF16 reference R:")
    print(
        "python3 tools/verify_numerics_kl.py compare "
        "--ref /tmp/kl_R.json "
        "--cand /tmp/kl_A.json /tmp/kl_B_ring.json /tmp/kl_B_full.json /tmp/kl_C.json /tmp/kl_C_4o6.json "
        "--json-out /tmp/kl_matrix_summary.json"
    )
    return 0


def cmd_self_test(_args: argparse.Namespace) -> int:
    # 1. Identical distribution -> exact 0.0 nats
    p = {"a": math.log(0.7), "b": math.log(0.2), "c": math.log(0.08)}
    assert topk_kl_nats(p, p) < 1e-12, f"expected ~0, got {topk_kl_nats(p, p)}"

    # 2. Analytical Bernoulli check (no tail): P=(0.8, 0.2), Q=(0.5, 0.5)
    p2 = {"x": math.log(0.8), "y": math.log(0.2)}
    q2 = {"x": math.log(0.5), "y": math.log(0.5)}
    expected_kl = 0.8 * math.log(0.8 / 0.5) + 0.2 * math.log(0.2 / 0.5)
    got_kl = topk_kl_nats(p2, q2)
    assert abs(got_kl - expected_kl) < 1e-9, f"expected {expected_kl}, got {got_kl}"

    # 3. Partially disjoint top-k supports must remain finite and >= 0
    q_disj = {"x": math.log(0.85), "z": math.log(0.10)}
    kl_disj = topk_kl_nats(p2, q_disj)
    assert math.isfinite(kl_disj) and kl_disj > 0.0

    # 4. Verdict thresholds match KL Numerics Verification Gate spec exactly
    assert classify_verdict(5e-4, 11, 12) == "EQUIVALENT"
    assert classify_verdict(5e-4, 10, 12) == "EQUIVALENT"
    assert classify_verdict(5e-4, 9, 12) == "BORDERLINE"
    assert classify_verdict(3e-3, 12, 12) == "BORDERLINE"
    assert classify_verdict(2e-2, 12, 12) == "MATERIALLY_LOSSY"
    assert classify_verdict(1e-5, 6, 12) == "MATERIALLY_LOSSY"

    # 5. End-to-end compare_captures() check on synthetic 12-prompt captures
    def _mk_doc(label: str, shift: float, diverge_count: int) -> dict[str, Any]:
        recs = []
        for i in range(12):
            div = i < diverge_count
            p_top = max(0.05, min(0.95, 0.90 - shift))
            p_alt = 1.0 - p_top - 0.02
            toks = [f"t{k}" if not (div and k == 5) else "DIFF" for k in range(20)]
            steps = [
                {
                    "token": t,
                    "logprob": math.log(p_top),
                    "top": {t: math.log(p_top), "alt": math.log(p_alt)},
                }
                for t in toks
            ]
            recs.append({
                "id": f"p{i:02d}",
                "text_sha16": "same" if not div else f"diff{i}",
                "steps": steps,
            })
        return {"label": label, "records": recs}

    ref_doc = _mk_doc("R", 0.0, 0)
    eq_doc = _mk_doc("A", 0.002, 1)
    lossy_doc = _mk_doc("C", 0.35, 7)

    res_eq = compare_captures(ref_doc, eq_doc)
    res_lossy = compare_captures(ref_doc, lossy_doc)
    assert res_eq["verdict"] == "EQUIVALENT", res_eq
    assert res_eq["prefix16_matched"] == 11, res_eq
    assert res_lossy["verdict"] == "MATERIALLY_LOSSY", res_lossy
    assert res_lossy["prefix16_matched"] == 5, res_lossy

    print(
        f"verify_numerics_kl.py self-test PASS: "
        f"kl_id=0.0, kl_bernoulli={got_kl:.6f} (exact), "
        f"synth_A={res_eq['verdict']} (med_kl={res_eq['median_first_kl_nats']:.2e}, p16={res_eq['prefix16_matched']}/12), "
        f"synth_C={res_lossy['verdict']} (med_kl={res_lossy['median_first_kl_nats']:.2e}, p16={res_lossy['prefix16_matched']}/12)"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="TensorFold 4-Config T=0 Numerics KL Verification Harness")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cap = sub.add_parser("capture", help="Capture T=0 logprobs from an OpenAI-compatible endpoint")
    p_cap.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:8889/v1")
    p_cap.add_argument("--model", default="Inkling-2-Mini-Derisked")
    p_cap.add_argument("--api-key", default="")
    p_cap.add_argument("--label", required=True, help="Config label (R, A, B_ring, B_full, C, C_4o6)")
    p_cap.add_argument("--prompts-jsonl", default=None, help="JSONL of saved prompts (defaults to 12 built-in sanity prompts)")
    p_cap.add_argument("--max-prompts", type=int, default=12)
    p_cap.add_argument("--max-tokens", type=int, default=48)
    p_cap.add_argument("--top-logprobs", type=int, default=20)
    p_cap.add_argument("--reasoning-effort", default="none", help="Chat template reasoning_effort (default: none for fast T=0 gate)")
    p_cap.add_argument("--timeout", type=float, default=300.0)
    p_cap.add_argument("--out", required=True, help="Output JSON path")
    p_cap.set_defaults(func=cmd_capture)

    p_cmp = sub.add_parser("compare", help="Compare candidate captures against reference R")
    p_cmp.add_argument("--ref", required=True, help="Reference capture JSON (config R)")
    p_cmp.add_argument("--cand", nargs="+", required=True, help="One or more candidate capture JSONs")
    p_cmp.add_argument("--prefix-k", type=int, default=16, help="Greedy prefix match length (default: 16)")
    p_cmp.add_argument("--json-out", default=None, help="Optional summary JSON output path")
    p_cmp.set_defaults(func=cmd_compare)

    p_mat = sub.add_parser("matrix-cmd", help="Print 1-command G4/5090 4-config KL gate recipe")
    p_mat.add_argument("--gpu", choices=("g4", "rtx5090", "rtx6000"), default="g4")
    p_mat.add_argument("--port", type=int, default=8889)
    p_mat.add_argument("--model", default="Inkling-2-Mini-Derisked")
    p_mat.add_argument("--prompts-jsonl", default="/path/to/saved_12x100k_prompts.jsonl")
    p_mat.set_defaults(func=cmd_matrix_cmd)

    p_st = sub.add_parser("self-test", help="Run offline unit tests for KL math and verdict thresholds")
    p_st.set_defaults(func=cmd_self_test)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
