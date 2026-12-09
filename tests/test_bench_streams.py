#!/usr/bin/env python3
"""Regression test for issue #4: tools/bench_streams.py importing tools/bench.py."""
import http.server
import json
import os
import subprocess
import sys
import threading
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _MockServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True


class _Handler(http.server.BaseHTTPRequestHandler):
    required_key = "bench-key"

    def log_message(self, fmt, *args):
        pass

    def _check_auth(self):
        if self.headers.get("Authorization") == f"Bearer {self.required_key}":
            return True
        self.send_response(401)
        self.end_headers()
        return False

    def do_GET(self):
        if self.path == "/v1/models":
            if not self._check_auth():
                return
            body = json.dumps({"data": [{"id": "mock-inkling"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        if not self._check_auth():
            return
        length = int(self.headers.get("Content-Length", "0"))
        req = json.loads(self.rfile.read(length).decode("utf-8"))
        prompt_text = " ".join(m.get("content", "") for m in req.get("messages", []))
        prompt_tokens = max(16, len(prompt_text.split()))
        completion_tokens = min(int(req.get("max_tokens", 16)), 16)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        chunk1 = {"choices": [{"index": 0, "delta": {"content": "OK"}, "finish_reason": None}]}
        chunk2 = {
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
            "tensorfold": {"prefill_seconds": 0.05, "tokens_per_second": 120.0},
        }
        self.wfile.write(f"data: {json.dumps(chunk1)}\n\n".encode())
        self.wfile.write(f"data: {json.dumps(chunk2)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class TestBenchStreams(unittest.TestCase):
    def test_bench_streams_runs_with_bench_module(self):
        srv = _MockServer(("127.0.0.1", 0), _Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            env = {k: v for k, v in os.environ.items() if k not in ("GITHUB_TOKEN", "GH_TOKEN")}
            env["TENSORFOLD_API_KEY"] = "bench-key"
            proc = subprocess.run(
                [
                    sys.executable,
                    os.path.join(REPO_ROOT, "tools", "bench_streams.py"),
                    f"http://127.0.0.1:{port}",
                    "--streams", "1,2",
                    "--tokens", "8",
                    "--sizes", "50",
                    "--reps", "1",
                ],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
            self.assertIn("decode prose 1 stream", proc.stdout)
            self.assertIn("decode code  2 streams", proc.stdout)
            self.assertIn("prefill", proc.stdout)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
