"""Give a run's supplementary image reviews the same transport deadline as native decisions."""
import atexit
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent / "private_runtime/most_vlm"
KINDS = frozenset(("native_cue_select", "native_cue_appearance", "native_pending_review", "native_pending_identity"))
PROFILE = "project_review_475"
MODEL = "gpt-4o-2024-11-20"


def run_server(gateway, pool, token, audit, handshake):
    class ReviewHandler(gateway.Handler):
        def do_POST(self):
            paths = {f"/{kind}/v1/chat/completions": kind for kind in KINDS}
            if self.path not in paths:
                return self.send_json(404, {"error": {"code": "unknown_kind"}})
            pool.context.review_kind = paths[self.path]
            self.path = "/v1/chat/completions"
            try:
                return super().do_POST()
            finally:
                del pool.context.review_kind

    gateway.MODELS = {MODEL: {MODEL}}
    gateway.audit = audit
    with gateway.TimedAcceptServer(("127.0.0.1", 0), ReviewHandler) as server:
        server.token = token
        server.pools = {MODEL: pool}
        handshake(server.server_port, server)
        server.serve_forever(poll_interval=.1)


def serve():
    os.umask(0o077)
    sys.path.insert(0, str(RUNTIME))
    import gateway

    lock = threading.Lock()
    def audit(event):
        data = dict(event, at=int(time.time()), transport_profile=PROFILE,
                    review_kind=getattr(exact.context, "review_kind", None))
        line = (json.dumps(data, separators=(",", ":"))+"\n").encode()
        with lock:
            fd = os.open(RUNTIME/"requests.jsonl", os.O_APPEND | os.O_WRONLY)
            try:
                if os.write(fd, line) != len(line):
                    raise OSError("incomplete gateway receipt")
            finally:
                os.close(fd)

    slots = json.loads((RUNTIME/"catalog.json").read_bytes())["slots"]
    allowed = {(row["slot"].split("-")[0], int(row["slot"].split("-")[1])) for row in slots
               if not row.get("catalog_ok") or MODEL in row["candidates"]}

    class ReviewPool(gateway.ExactModelPool):
        def dispatch(self, messages, options, received_at, limit_reply):
            self.context.profile = PROFILE
            self.context.received_at = received_at
            self.context.deadline = received_at + 475
            limit_reply(received_at + 480)
            try:
                if options.get("enable_thinking") is False:
                    options = {k:v for k,v in options.items() if k!="enable_thinking"}
                return self.decision.complete(messages, **options)
            finally:
                del self.context.profile, self.context.received_at, self.context.deadline

    exact = ReviewPool(RUNTIME, allowed, audit, gateway.load_frozen_system())
    def announce(port, server):
        def on_disconnect():
            sys.stdin.buffer.read()
            server.shutdown()
        threading.Thread(target=on_disconnect,daemon=True).start()
        print(port, flush=True)
    run_server(gateway, exact, gateway.make_token(), audit, announce)


class ProjectReviewTransport:
    def __init__(self):
        self.child = None
        self.port = None
        atexit.register(self.close)

    def start(self):
        if self.child is not None:
            if self.child.poll() is not None:
                raise ReviewTransportFailure("supplementary transport stopped")
            return
        pid = int((RUNTIME/"gateway.pid").read_text())
        assert any(part.endswith(b"/gateway.py") for part in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0"))
        python = Path(f"/proc/{pid}/exe").resolve(strict=True)
        child_env = os.environ.copy()
        for key in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH", "LD_PRELOAD"):
            child_env.pop(key, None)
        self.child = subprocess.Popen([str(python), "-B", str(Path(__file__).resolve()), "--serve"],
                                      stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=child_env)
        try:
            if not select.select([self.child.stdout],[],[],20)[0]:
                raise ReviewTransportFailure("review transport readiness timeout")
            self.port = int(self.child.stdout.readline())
            if not 0 < self.port < 65536:
                raise ReviewTransportFailure("invalid private review port")
        except Exception:
            self.close()
            raise

    def close(self):
        if self.child is None:
            return
        child,self.child = self.child,None
        child.stdin.close()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill();child.wait()
        finally:
            child.stdout.close()


class ReviewTransportFailure(Exception):
    """Stop this experiment after a failed transport rather than replay a possibly billed request."""


def attach_review_transport(policy):
    if getattr(policy,"_project_review_transport",None) is not None:
        return policy
    transport = ProjectReviewTransport()
    original = policy._chat
    def reviewed(obs,job,kind,prompt,images):
        if kind not in KINDS:
            return original(obs,job,kind,prompt,images)
        client = policy.vlm
        if client.model != MODEL or client.timeout < 480:
            raise ReviewTransportFailure("unexpected pinned model or client deadline")
        transport.start()
        previous = client.api_url
        client.api_url = f"http://127.0.0.1:{transport.port}/{kind}/v1"
        try:
            result = original(obs,job,kind,prompt,images)
            if result is None and getattr(client,"_last_error",None):
                raise ReviewTransportFailure("supplementary HTTP request failed; see gateway receipt")
            return result
        finally:
            client.api_url = previous
    policy._chat = reviewed
    policy._project_review_transport = transport
    return policy


if __name__=="__main__" and sys.argv[1:]==["--serve"]:
    serve()
