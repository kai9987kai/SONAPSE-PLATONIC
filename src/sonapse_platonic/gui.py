"""Local GUI (stdlib HTTP server, 127.0.0.1 only): chat, run experiments in background
subprocesses with live logs, validate artifacts, browse recorded results and the observatory."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "utf-8"}
JOBS: dict = {}
_chat = None
_lock = threading.Lock()
ACTIONS = {
    "validate": [sys.executable, "-m", "sonapse_platonic.cli", "validate"],
    "test": [sys.executable, "-m", "pytest", "-q", "-W", "ignore"],
    "discover": [sys.executable, "-m", "sonapse_platonic.cli", "discover"],
    "report": [sys.executable, "-m", "sonapse_platonic.cli", "report"],
    "observatory": [sys.executable, "-m", "sonapse_platonic.cli", "observatory"],
}
for c in ("alignment", "distil", "structure"):
    for t in ("smoke", "pilot"):
        ACTIONS[f"run:{c}:{t}"] = [sys.executable, "-m", "sonapse_platonic.cli", "run", c, t]


def start_job(action):
    jid = uuid.uuid4().hex[:8]
    job = {"id": jid, "action": action, "status": "running", "log": []}
    JOBS[jid] = job

    def work():
        p = subprocess.Popen(ACTIONS[action], cwd=ROOT, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            job["log"].append(line.rstrip())
            del job["log"][:-400]
        job["status"] = "done" if p.wait() == 0 else f"failed ({p.returncode})"
    threading.Thread(target=work, daemon=True).start()
    return job


def results():
    out = {}
    for p in sorted((ROOT / "reports" / "results").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        out[p.stem] = {"tier": d.get("tier"), "seeds": d.get("seeds"), "summary": d.get("summary")}
    return out


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else (json.dumps(body, default=str) if ctype == "application/json" else body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/":
            return self._send(200, (Path(__file__).parent / "gui.html").read_bytes(), "text/html")
        if self.path == "/observatory":
            p = ROOT / "observatory" / "index.html"
            return self._send(200, p.read_bytes() if p.exists() else b"Build it first (Observatory button).", "text/html")
        if self.path == "/api/results":
            return self._send(200, results())
        if self.path == "/api/tables":
            p = ROOT / "reports" / "RESULTS_TABLES.md"
            return self._send(200, {"md": p.read_text(encoding="utf-8") if p.exists() else ""})
        if self.path == "/api/jobs":
            return self._send(200, [{k: v for k, v in j.items() if k != "log"} for j in JOBS.values()])
        if self.path.startswith("/api/job/"):
            j = JOBS.get(self.path.rsplit("/", 1)[-1])
            return self._send(200 if j else 404, j or {"error": "no such job"})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return self._send(400, {"error": "bad json"})
        if self.path == "/api/chat":
            global _chat
            with _lock:
                if _chat is None:
                    from .chat import ChatAgent
                    _chat = ChatAgent()
                ans, route, conf = _chat.respond(str(body.get("msg", ""))[:2000])
            return self._send(200, {"answer": ans, "route": route, "confidence": conf})
        if self.path == "/api/run":
            a = body.get("action")
            if a not in ACTIONS:
                return self._send(400, {"error": "unknown action"})
            if any(j["status"] == "running" and j["action"].startswith("run:") for j in JOBS.values()) and a.startswith("run:"):
                return self._send(409, {"error": "an experiment is already running (one at a time, per nexus resource profile)"})
            return self._send(200, start_job(a))
        self._send(404, {"error": "not found"})


def main(port: int = 8777):
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    print(f"SONAPSE-PLATONIC GUI on http://127.0.0.1:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8777)
