#!/usr/bin/env python3
"""Unit tests for tools/compact_proxy.py (stdlib unittest, zero external dependencies)."""
from __future__ import annotations

import http.server
import json
import os
import sys
import threading
import unittest
import urllib.request
from typing import Any, Dict, List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tools")))
import compact_proxy as cp  # noqa: E402


def _build_conversation(n_pairs: int, tool_chars: int = 8000, reas_chars: int = 2000) -> List[Dict[str, Any]]:
    msgs: List[Dict[str, Any]] = [
        {"role": "system", "content": "SYSTEM_PROMPT_VERBATIM " + ("S" * 500)},
        {"role": "user", "content": "FIRST_USER_TASK_VERBATIM " + ("U" * 500)},
    ]
    for i in range(n_pairs):
        msgs.append({
            "role": "assistant",
            "reasoning_content": f"step {i} thoughts " + ("R" * reas_chars),
            "content": "",
            "tool_calls": [{"id": f"call_{i}", "type": "function", "function": {"name": "bash", "arguments": '{"cmd":"ls"}'}}],
        })
        msgs.append({
            "role": "tool",
            "tool_call_id": f"call_{i}",
            "content": f"tool_out_{i} " + ("T" * tool_chars),
        })
    return msgs


class CompactProxyTests(unittest.TestCase):
    def _state(self, **overrides: Any) -> cp.ProxyState:
        params: Dict[str, Any] = {
            "compact_token_limit": 20000,
            "compact_hard_overflow_tokens": 24000,
            "compact_step": 8,
            "compact_min_yield_chars": 24000,
            "quiet": True,
        }
        params.update(overrides)
        return cp.ProxyState(cp.ProxyConfig(**params))

    def test_preserves_system_first_user_and_recent_8_verbatim(self) -> None:
        msgs = _build_conversation(14, tool_chars=8000, reas_chars=2000)
        state = self._state()
        out, freed, count = cp.compact_context({"messages": msgs}, state, target_free=48000)
        self.assertGreater(freed, 24000)
        self.assertGreater(count, 0)
        new_msgs = out["messages"]
        self.assertEqual(new_msgs[0], msgs[0])
        self.assertEqual(new_msgs[1], msgs[1])
        self.assertEqual(new_msgs[-8:], msgs[-8:])
        # Stale assistant reasoning dropped while tool_calls stayed intact
        self.assertNotIn("reasoning_content", new_msgs[2])
        self.assertEqual(new_msgs[2]["tool_calls"], msgs[2]["tool_calls"])

    def test_monotone_watermarks_and_min_yield_pinning(self) -> None:
        msgs = _build_conversation(12, tool_chars=8000, reas_chars=2000)
        state = self._state(compact_token_limit=10000, compact_hard_overflow_tokens=200000)
        fp = cp.conversation_fingerprint(msgs)

        # Turn 1: triggers initial level-1 compaction and pins watermarks
        b1, changed1 = cp.maybe_compact_proactive({"messages": msgs}, state)
        self.assertTrue(changed1)
        wm_a = state.watermarks.get_levels(fp)
        self.assertGreater(wm_a[0], 0)
        self.assertGreaterEqual(wm_a[0], wm_a[1])
        self.assertGreaterEqual(wm_a[1], wm_a[2])

        # Turn 2: add one tiny turn (< min_yield_chars=24000) -> MUST pin existing watermark unchanged
        msgs2 = list(msgs) + [
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "small follow-up"},
        ]
        b2, changed2 = cp.maybe_compact_proactive({"messages": msgs2}, state)
        self.assertTrue(changed2)
        wm_b = state.watermarks.get_levels(fp)
        self.assertEqual(wm_a, wm_b)
        # Compacted prefix up to len(msgs) is bit-identical -> 100% KV reuse!
        self.assertEqual(b1["messages"], b2["messages"][: len(msgs)])

    def test_escalates_levels_monotonically_near_hard_overflow(self) -> None:
        msgs = _build_conversation(10, tool_chars=4000, reas_chars=500)
        state = self._state(compact_token_limit=2000, compact_hard_overflow_tokens=3000, compact_min_yield_chars=100)
        fp = cp.conversation_fingerprint(msgs)
        # Step through levels 1 -> 2 -> 3
        for _ in range(5):
            cp.compact_context({"messages": msgs}, state, target_free=20000, allow_second_pass=True, min_yield_chars=100, include_tail=True)
        wm1, wm2, wm3 = state.watermarks.get_levels(fp)
        self.assertGreaterEqual(wm1, wm2)
        self.assertGreaterEqual(wm2, wm3)
        self.assertGreater(wm2, 0)

    def test_live_token_calibration_updates_estimate(self) -> None:
        cal = cp.TokenCalibrator(default_cpt=3.2)
        t0, cpt0 = cal.estimate_tokens("conv1", 32000)
        self.assertAlmostEqual(cpt0, 3.2)
        self.assertEqual(t0, 10000)
        cal.observe("conv1", 32000, 16000)  # first real sample -> cpt = 2.0
        t1, cpt1 = cal.estimate_tokens("conv1", 20000)
        self.assertAlmostEqual(cpt1, 2.0)
        self.assertEqual(t1, 10000)
        cal.observe("conv1", 32000, 8000)   # second real sample (4.0) -> EMA = 3.0
        t2, cpt2 = cal.estimate_tokens("conv1", 30000)
        self.assertAlmostEqual(cpt2, 3.0)
        self.assertEqual(t2, 10000)

    def test_bv_guardrail_enforces_top_k_64_for_min_p_and_top_p(self) -> None:
        state_on = self._state(min_p_bv_guard=True, bv_safe_top_k=64)
        req_minp: Dict[str, Any] = {"model": "m", "messages": [], "min_p": 0.04}
        self.assertTrue(cp.guard_bv_sampling(req_minp, state_on))
        self.assertEqual(req_minp["top_k"], 64)

        req_topp: Dict[str, Any] = {"model": "m", "messages": [], "top_p": 0.95, "top_k": 128}
        self.assertTrue(cp.guard_bv_sampling(req_topp, state_on))
        self.assertEqual(req_topp["top_k"], 64)

        # Already safe (top_k=32 or full-vocab min_p=0 & top_p=1) -> untouched
        req_safe1: Dict[str, Any] = {"model": "m", "messages": [], "min_p": 0.04, "top_k": 32}
        self.assertFalse(cp.guard_bv_sampling(req_safe1, state_on))
        self.assertEqual(req_safe1["top_k"], 32)

        req_safe2: Dict[str, Any] = {"model": "m", "messages": [], "top_p": 1.0, "min_p": 0.0}
        self.assertFalse(cp.guard_bv_sampling(req_safe2, state_on))
        self.assertNotIn("top_k", req_safe2)

        # Guard disabled -> leaves top_k unset
        state_off = self._state(min_p_bv_guard=False)
        req_off: Dict[str, Any] = {"model": "m", "messages": [], "min_p": 0.04}
        self.assertFalse(cp.guard_bv_sampling(req_off, state_off))
        self.assertNotIn("top_k", req_off)

    def test_http_passthrough_compacts_and_calibrates(self) -> None:
        seen_bodies: List[Dict[str, Any]] = []

        class FakeUpstream(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or "0")
                payload = json.loads(self.rfile.read(n).decode("utf-8"))
                seen_bodies.append(payload)
                resp = json.dumps({
                    "id": "cmpl_test",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 12000, "completion_tokens": 1},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        up_srv = cp.ThreadingHTTPServer(("127.0.0.1", 0), FakeUpstream)
        up_port = up_srv.server_address[1]
        t_up = threading.Thread(target=up_srv.serve_forever, daemon=True)
        t_up.start()

        state = self._state(
            upstream=f"http://127.0.0.1:{up_port}",
            compact_token_limit=10000,
            compact_hard_overflow_tokens=20000,
        )
        px_srv = cp.ThreadingHTTPServer(("127.0.0.1", 0), cp.make_handler(state))
        px_port = px_srv.server_address[1]
        t_px = threading.Thread(target=px_srv.serve_forever, daemon=True)
        t_px.start()

        try:
            msgs = _build_conversation(12, tool_chars=8000, reas_chars=2000)
            req = urllib.request.Request(
                f"http://127.0.0.1:{px_port}/v1/chat/completions",
                data=json.dumps({"model": "Inkling-2-Mini", "messages": msgs, "min_p": 0.05}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["choices"][0]["message"]["content"], "ok")

            self.assertEqual(len(seen_bodies), 1)
            self.assertEqual(seen_bodies[0]["top_k"], 64)
            self.assertEqual(state.metrics["context_compactions"], 1)
            self.assertEqual(state.metrics["bv_guards_applied"], 1)
            # Calibration observed real prompt_tokens=12000
            fp = cp.conversation_fingerprint(msgs)
            self.assertIn(fp, state.calibrator._cpt)
        finally:
            px_srv.shutdown()
            px_srv.server_close()
            up_srv.shutdown()
            up_srv.server_close()


if __name__ == "__main__":
    unittest.main()
