# SWE-bench Pro V2 Tooling, 210K Compaction Proxy & 0 B Default SSD-Write Notes

This directory packages the optional, zero-engine-patch tooling used to reproduce high-context agentic SWE-bench Pro V2 HARD-51 runs on Inkling-2-Mini TensorFold.

## 1. Minimal 210K Stale-Reasoning Compaction Proxy (`tools/compact_proxy.py`)

`tools/compact_proxy.py` is a self-contained, Python 3 stdlib-only OpenAI-compatible HTTP proxy (no third-party packages, zero disk writes) that sits in front of `tensorfold-native serve` (`http://127.0.0.1:8888`):

- **Live-calibrated watermark-quantized compaction (`CONTEXT_COMPACT_TOKEN_LIMIT=210000`, `COMPACT_MIN_YIELD_CHARS=24000`, `COMPACT_STEP=8`):**
  - Calibrates characters-per-token directly from upstream `usage.prompt_tokens`.
  - Maintains nested monotone watermarks `wm1 >= wm2 >= wm3 >= 0` quantized to multiples of 8 messages so consecutive turns send a bit-identical compacted prefix (preserving KV cache hits) until at least 24,000 chars of new compactable mass accrues (or hard-overflow threshold ~250K is reached).
  - Always preserves `messages[0]`, the first non-empty user message, tool definitions, and the most recent 8 messages 100% verbatim.
- **Block-Verification sampling guardrail (`MIN_P_BV_GUARD=1`, `BV_SAFE_TOP_K=64`):**
  - Clients passing `min_p > 0` or `0 < top_p < 1` with `top_k=0` or `top_k > 64` silently disable DFlash2 Block Verification (`mini_bv`, Sun et al., ICLR 2025) and fall back to the slower keyed race.
  - When enabled (default), clamps `top_k=64` and logs a one-time warning on `stderr` so Block Verification remains 100% active.

```bash
# Run alongside ./start.sh (default port 8888):
python3 tools/compact_proxy.py --upstream http://127.0.0.1:8888 --port 8889

# Run unit tests:
python3 -m unittest tests/test_compact_proxy.py -v
```

## 2. SWE-bench Pro V2 Harness Teardown Patch (`host_mini_swe_try_finally.patch`)

`host_mini_swe_try_finally.patch` applies to `v2/tooling/host_mini_swe.py` in [`scaleapi/SWE-bench_Pro-os`](https://github.com/scaleapi/SWE-bench_Pro-os) (MIT License, Copyright 2026 Scale AI, Inc.) and fixes three host-side harness bugs:

1. **Container `uname` detection:** Reads `uname` inside the Linux container instead of leaking host macOS/Darwin `platform.uname()` into container prompt templates.
2. **`try / finally` `model.patch` capture:** Guarantees `result.json` and `model.patch` are captured even if `agent.run` raises (`LimitsExceeded`, `CancelledError`, `BadRequestError`).
3. **`sandbox.cancel()` & `wall_time_limit_seconds`:** Cancels orphaned worker threads before teardown/verifier runs (preventing `.git/index.lock` races) and enforces `wall_time_limit_seconds = budget - 60`.

### Measured Provenance (SWE-bench Pro V2 HARD-51)

- **Baseline TensorFold `v3.5` (no compaction):** `34/51`
- **With 210K stale-reasoning compaction + `host_mini_swe_try_finally.patch` (exact lossless attention & exact experts, `T=1.0`):**
  - `command_timeout=300s`: **`39/51`** (fresh-sandbox `PatchReplayAgent` parity verified)
  - `command_timeout=60s`: **`32/39`** on the 39-task subset

## 3. 0 B Default Inference SSD-Write Verification

Neither `start.sh` nor `tools/compact_proxy.py` passes `--prompt-cache-disk` or sets `TF_INKLING2_KV_DISK_DIR` unless explicitly opted in by the operator. Default inference performs **0 B of SSD writes** for KV or prompt caching.
