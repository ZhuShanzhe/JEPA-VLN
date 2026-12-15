"""One ID per real model call. Recover a lost reply by reading that ID's broker receipt."""
from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Lock
import time
from urllib.parse import urlsplit
from uuid import uuid4

import requests

MODEL = "gpt-4o-2024-11-20"
REVIEW_KINDS = {"native_cue_select", "native_cue_appearance", "native_pending_review", "native_pending_identity"}
POST_TIMEOUT = (5, 1230)
GET_TIMEOUT = (5, 15)
MAX_SAFE_RESENDS = 2


class GuardBlocked(BaseException):
    """Stop outside MOST-Nav's catch-Exception-to-deterministic-action fallback."""


def encoded(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",",":"), sort_keys=True, allow_nan=False).encode("utf8")


def private_write(path, contents):
    pending = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    if not isinstance(contents, bytes):
        contents = encoded(contents)
    with os.fdopen(os.open(pending, os.O_WRONLY|os.O_EXCL|os.O_CREAT, 0o600), "wb") as stream:
        stream.write(contents)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


class ReceiptTransport:
    def __init__(self, client, endpoint, private_dir):
        url = urlsplit(endpoint)
        if (url.scheme != "http" or url.hostname not in {"127.0.0.1","::1"} or not url.port
                or url.username or url.password or url.query or url.fragment or url.path not in ("", "/")):
            raise ValueError("A loopback broker origin is required")
        if not client.enabled or client.model != MODEL or not client.api_key:
            raise ValueError("Unconfigured or unpinned decision client")
        self.client = client
        self.endpoint = endpoint.rstrip("/")
        self.private = Path(private_dir)
        self.private.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.private.is_symlink() or self.private.stat().st_mode & 0o077:
            raise ValueError("A private experiment directory (0700) is required")
        self.session = requests.Session()
        self.session.trust_env = False
        self.call = ContextVar("nav_client_call", default=("decision","json"))
        self.pending_trace = ContextVar("nav_confirmed_receipt", default=None)
        self.trace_lock = Lock()
        self.sleep = time.sleep

    def post(self, _url, headers, json, timeout):
        # MOST-Nav catches every Exception in _send. Prevent I/O/serialization failures here
        # from being interpreted as a successful physical transition with a fallback action.
        try:
            return self._deliver(dict(headers), json)
        except Exception as exc:
            raise GuardBlocked("Local transport fault: " + type(exc).__name__) from exc

    def _deliver(self, headers, payload):
        kind,parser = self.call.get()
        if payload.get("model") != MODEL or not isinstance(payload.get("messages"),list):
            raise GuardBlocked("Unexpected outgoing model or missing messages")
        if headers.get("Authorization") != "Bearer " + self.client.api_key:
            raise GuardBlocked("Missing run-scoped broker authorization")
        rid = uuid4().hex
        folder = self.private / rid
        folder.mkdir(mode=0o700)
        headers["X-Run-Request-ID"] = rid
        json_bytes = encoded(payload)
        private_write(folder/"request.json", dict(request_id=rid, kind=kind, parser=parser, model=MODEL,
                        payload_sha256=sha256(json_bytes).hexdigest(), messages_sha256=sha256(encoded(payload["messages"])).hexdigest()))
        method = "POST"
        resends = 0
        had_pause = False
        previously_unknown = False
        def mark(state, *, terminal=False):
            nonlocal had_pause
            had_pause = True
            private_write(folder/"paused.json", dict(active=True, state=state,terminal=terminal,request_id=rid,
                          safe_resends=resends, next="stop" if terminal else "poll_same_receipt", unix=time.time()))
            if terminal:
                raise GuardBlocked("Model transport paused: "+state+" ("+rid+")")
        while True:
            if method == "POST":
                path = f"/{kind}/v1/chat/completions"
                options = dict(data=json_bytes, timeout=POST_TIMEOUT)
            else:
                path = "/receipt/"+rid
                options = dict(timeout=GET_TIMEOUT)
            try:
                reply = self.session.request(method, self.endpoint+path, headers=headers,
                                             allow_redirects=False, **options)
            except requests.exceptions.RequestException:
                # This error alone cannot tell whether the broker received/replied to the POST.
                mark("broker_connection_uncertain")
                method = "GET"
                self.sleep(15)
                continue
            code = reply.status_code
            if code == 200:
                private_write(folder/"response.body", reply.content)
                try:
                    incoming = reply.json()
                    good = isinstance(incoming,dict) and incoming.get("model")==MODEL
                    choices = incoming.get("choices") if good else None
                    good = (isinstance(choices,list) and bool(choices) and isinstance(choices[0],dict)
                            and choices[0].get("finish_reason") not in ("length","content_filter","tool_calls","function_call")
                            and isinstance(choices[0].get("message"),dict)
                            and isinstance(choices[0]["message"].get("content"),(str,list)))
                    if good:
                        parsed = self.client._extract_text(incoming) if parser=="text" else self.client._extract_json(incoming)
                        good = bool(parsed) if parser=="text" else isinstance(parsed,dict)
                except (ValueError, TypeError, KeyError, IndexError):
                    good=False
                if not good:
                    mark("invalid_completion_or_model", terminal=True)
                meta=dict(request_id=rid, kind=kind, response_sha256=sha256(reply.content).hexdigest(),
                          parsed_response_sha256=sha256(encoded(incoming)).hexdigest(),
                          recovered_by_receipt=method=="GET", safe_resends=resends)
                private_write(folder/"accepted.json",meta)
                if had_pause:
                    private_write(folder/"paused.json",dict(active=False,state="resolved",**meta))
                self.pending_trace.set((folder,meta))
                return reply
            try:
                data=reply.json()
            except ValueError:
                data={}
            state=data.get("state") if isinstance(data,dict) else None
            if code==503 and state=="explicit_safe_retry_only":
                if previously_unknown:
                    mark("inconsistent_receipt_after_unknown",terminal=True)
                if resends>=MAX_SAFE_RESENDS:
                    mark("safe_retry_limit",terminal=True)
                resends+=1
                private_write(folder/f"safe_retry_{resends}.json",dict(state=state,request_id=rid,from_method=method))
                self.sleep(2**resends)
                method="POST"
                continue
            if ((code==202 and state=="in_flight") or (code==409 and state=="outcome_unknown")
                    or (method=="GET" and code==404 and state=="unseen")):
                previously_unknown = previously_unknown or state=="outcome_unknown"
                mark(state)
                method="GET"
                self.sleep(30)
                continue
            # An unclassified 5xx/gateway timeout may have lost the original reply.
            if code>=500:
                mark("broker_server_error_"+str(code))
                method="GET"
                self.sleep(30)
                continue
            mark("terminal_error" if code==422 and state=="terminal_error" else
                 "payload_conflict" if code==409 and state=="payload_conflict" else
                 "unexpected_broker_status_"+str(code),terminal=True)


def attach_client(agent, endpoint, private_dir):
    client=agent.vlm
    current=getattr(client, "_receipt_transport", None)
    if current is not None:
        if current.endpoint!=endpoint.rstrip("/") or current.private!=Path(private_dir):
            raise ValueError("Decision client already bound to another recovery run")
        return current
    transport=ReceiptTransport(client,endpoint,private_dir)
    original_trace=client._trace
    @wraps(original_trace)
    def linked_trace(kind,prompt,images,response,parsed):
        with transport.trace_lock:
            before=client._trace_seq
            result=original_trace(kind,prompt,images,response,parsed)
            link=transport.pending_trace.get()
            if link is not None:
                folder,meta=link
                if meta["parsed_response_sha256"]!=sha256(encoded(response)).hexdigest():
                    raise GuardBlocked("Native trace and broker answer disagree")
                call_id=(f"{client._trace_session}:{client._trace_seq}" if client._trace_seq==before+1 else None)
                try:
                    private_write(folder/"trace_link.json",dict(request_id=meta["request_id"],broker_kind=meta["kind"],
                        native_kind=kind,call_id=call_id,parsed_response_sha256=meta["parsed_response_sha256"],
                        user_prompt_sha256=sha256(prompt.encode()).hexdigest()))
                except OSError as exc:
                    raise GuardBlocked("Cannot persist the native trace link") from exc
                transport.pending_trace.set(None)
            return result
    client._trace=linked_trace
    def install(name, default_kind, parser):
        original=getattr(client,name)
        @wraps(original)
        def route(*args,**kwargs):
            kind=default_kind
            if name=="chat_json":
                supplied=kwargs.get("trace_kind", args[2] if len(args)>2 else "decision")
                kind=supplied if supplied in REVIEW_KINDS or supplied=="healthcheck" else "decision"
            token=transport.call.set((kind,parser))
            pending=transport.pending_trace.set(None)
            try:
                return original(*args,**kwargs)
            finally:
                transport.pending_trace.reset(pending)
                transport.call.reset(token)
        setattr(client,name,route)
    install("chat_json","decision","json")
    install("chat_text","decision","text")
    install("probe","healthcheck","json")
    client._post_fn=transport.post
    client._receipt_transport=transport
    return transport
