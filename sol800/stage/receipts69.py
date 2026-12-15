"""Reuse durable identical replies, including confirmed output-length stops."""
import hashlib
import json
from pathlib import Path
import fcntl
import time

ROOT = Path(__file__).resolve().parent.parent
STAGES = ("astra_track_prompt15_20261205","astra_stationary15_20261205","astra_continuous15_20261205",
          "astra_endpoint_budget_20261205","astra_recovery_full_20261205","astra_revision_full_20261205")


def install(transport):
    actual = transport._upstream
    archive = {}
    run = Path(__file__).resolve().parent
    local = sorted(run.glob("transport_case_*"))
    sources = local
    pending = set()
    allowed = run/"timeout_replay_authorized_private.json"
    authorization = json.loads(allowed.read_bytes()) if allowed.is_file() else {}
    allowed_timeout = None
    for source in sources:
        for group in ("astra_upper_private","astra_caption_private"):
            for p in (source/group).rglob("request.json"):
                acc = p.parent/"accepted.json"
                req = json.loads(p.read_bytes())
                if req.get("model")!=transport.MODEL:
                    continue
                if not acc.is_file():
                    paused = p.parent/"paused.json"
                    if paused.is_file() and json.loads(paused.read_bytes()).get("possible_charge"):
                        key=req["provider_payload_sha256"]
                        reply=p.parent/"provider_reply.json"
                        response=p.parent/"response.body"
                        if reply.is_file() and response.is_file():
                            metadata=json.loads(reply.read_bytes())
                            raw=response.read_bytes()
                            if metadata.get("http")==200 and metadata.get("sha256")==hashlib.sha256(raw).hexdigest():
                                body=json.loads(raw)
                                from astra_completion import complete_text_reply
                                if (req.get("kind")=="decision" and req.get("parser")=="json"
                                        and complete_text_reply(body,transport.MODEL)):
                                    archive.setdefault(key,(p.parent,metadata["sha256"]))
                                    continue
                                choices=body.get("choices") or []
                                if body.get("model")==transport.MODEL and len(choices)==1 and choices[0].get("finish_reason")=="length":
                                    archive.setdefault(key,(p.parent,metadata["sha256"]))
                                    continue
                        pending.add(key)
                        if (authorization.get("payload_sha256")==key and authorization.get("request_id")==p.parent.name
                                and authorization.get("archive")==source.name
                                and json.loads(paused.read_bytes()).get("state")=="outcome_unknown_timeout"):
                            allowed_timeout=key
                    continue
                receipt = json.loads(acc.read_bytes())
                if receipt.get("status")==200:
                    archive.setdefault(req["provider_payload_sha256"], (p.parent,receipt["response_sha256"]))
    def dispatch(wire):
        key=hashlib.sha256(wire).hexdigest()
        match = archive.get(key)
        if match:
            folder,response_hash=match
            original=(folder/"provider_request.body").read_bytes()
            raw=(folder/"response.body").read_bytes()
            assert original==wire and response_hash==hashlib.sha256(raw).hexdigest()
            import request_failover
            receipt=folder/"accepted.json"
            if receipt.is_file():
                request_failover.note_replayed(json.loads(receipt.read_bytes()))
            return 200,None,json.loads(raw)
        if key in pending and key!=allowed_timeout:
            raise transport.AstraRunBlocked("An identical request has an unresolved provider receipt")
        with (run/"trial19"/"provider.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            timeout_retried=key==allowed_timeout
            if timeout_retried:
                retry_log=run/"timeout_replay_started_private.json"
                try:
                    with retry_log.open("x") as record:
                        json.dump(dict(payload_sha256=key,time=time.time()),record)
                except FileExistsError:
                    raise transport.AstraRunBlocked("The authorized timeout retry was already submitted")
            import request_failover
            policy=json.loads((transport.RUNTIME/"request_failover.json").read_bytes())
            if transport.MODEL in policy["apiyi_routes"]:
                return actual(wire)
            for n, delay in enumerate((20,45,90,140,None)):
                try:
                    reply=actual(wire)
                except Exception as error:
                    if (not authorization.get("allow_current_timeout_retry") or timeout_retried
                            or type(error).__name__!="_TransportError" or not error.delivered or error.reason!="timeout"):
                        raise
                    with (run/"trial19"/"upstream_attempts_private.jsonl").open("a") as ledger:
                        ledger.write(json.dumps(dict(sha=key,attempt=n+1,time=time.time(),
                            failure="outcome_unknown_timeout",possible_charge=True,authorized_retry=True))+"\n")
                    timeout_retried=True
                    reply=actual(wire)
                raw = json.dumps(reply[2],ensure_ascii=False).lower()
                capacity = reply[0]==429 and any(x in raw for x in ("饱和","capacity","overload","rate limit"))
                with (run/"trial19"/"upstream_attempts_private.jsonl").open("a") as ledger:
                    ledger.write(json.dumps(dict(sha=key,http=reply[0],attempt=n+1,time=time.time(),
                        capacity=capacity))+"\n")
                if not capacity or delay is None:
                    return reply
                try:
                    retry_after=float(reply[1]) if reply[1] else 0.
                except ValueError:
                    retry_after=0.
                time.sleep(max(delay,min(200,retry_after)))
    transport._upstream=dispatch
