#!/usr/bin/env python3
"""Regression test for issue #5: start.sh sending TENSORFOLD_API_KEY on /v1/* requests."""
import http.server
import json
import os
import subprocess
import threading
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class _MockServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True


def _make_handler(required_key=None):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _check_auth(self):
            if required_key is None or self.headers.get("Authorization") == f"Bearer {required_key}":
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
            _ = self.rfile.read(length)
            body = json.dumps({
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "reasoning": "thinking", "content": "OK"},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


class TestStartShAuth(unittest.TestCase):
    def test_served_name_and_smoke_send_auth_when_key_set(self):
        srv = _MockServer(("127.0.0.1", 0), _make_handler(required_key="secret-token-123"))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            start_sh = os.path.join(REPO_ROOT, "start.sh")
            with open(start_sh, "r", encoding="utf-8") as f:
                src = f.read()
            self.assertIn("api_curl", src)
            self.assertNotIn('-H "Authorization: Bearer', src)

            script = f"""
set -euo pipefail
URL="http://127.0.0.1:{port}"
TENSORFOLD_API_KEY="secret-token-123"
eval "$(awk '/^api_curl\\(\\)/,/^\\}}$/' '{start_sh}')"
eval "$(awk '/^served_name\\(\\)/,/^\\}}$/' '{start_sh}')"
[[ "$(served_name)" == "mock-inkling" ]]
smoke=$(api_curl --max-time 10 "$URL/v1/chat/completions" -H 'Content-Type: application/json' \\
  -d '{{"model":"mock-inkling","max_tokens":8,"messages":[{{"role":"user","content":"Reply with OK."}}]}}' |
  python3 -c 'import json,sys; r=json.load(sys.stdin); print(r["choices"][0]["message"]["content"])')
[[ "$smoke" == "OK" ]]
"""
            env = {k: v for k, v in os.environ.items() if k not in ("GITHUB_TOKEN", "GH_TOKEN")}
            proc = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=15)
            self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_api_curl_works_without_key_under_set_u(self):
        srv = _MockServer(("127.0.0.1", 0), _make_handler(required_key=None))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            start_sh = os.path.join(REPO_ROOT, "start.sh")
            script = f"""
set -euo pipefail
URL="http://127.0.0.1:{port}"
unset TENSORFOLD_API_KEY
eval "$(awk '/^api_curl\\(\\)/,/^\\}}$/' '{start_sh}')"
eval "$(awk '/^served_name\\(\\)/,/^\\}}$/' '{start_sh}')"
[[ "$(served_name)" == "mock-inkling" ]]
"""
            env = {k: v for k, v in os.environ.items() if k not in ("GITHUB_TOKEN", "GH_TOKEN", "TENSORFOLD_API_KEY")}
            proc = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=15)
            self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
