"""Project-local upper-model transport. Provider credentials never enter model messages or receipts."""
from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import time

import requests

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RUNTIME=ROOT/'private_runtime/most_vlm'
MODEL='gpt-6.2-astra'
HOST='api.apiyi.com'
SLOT=3
LOCAL_URL='http://127.0.0.1:1/astra-wrapper-required/v1'
PLACEHOLDER='project-local-wrapper'
sys.path.insert(0,str(RUNTIME))
import pool
import request_failover

def load_guard():
    path=ROOT/'native_color_authority_20261203/full_retry/client_guard.py'
    spec=importlib.util.spec_from_file_location('astra_original_receipt_helpers',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

_guard=load_guard()
class AstraRunBlocked(_guard.GuardBlocked):
    """Fail closed outside the native HTTP fallback."""
encoded=_guard.encoded
put=_guard.private_write
read=lambda p:json.loads(p.read_bytes())
sha=lambda data:sha256(data).hexdigest()

def private(path):
    path=Path(path)
    path.mkdir(mode=0o700,parents=True,exist_ok=True)
    info=path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid!=os.geteuid() or info.st_mode&0o077:
        raise AstraRunBlocked('Private, owner-only run directory required: '+str(path))
    return path

def key_for(context,kind,payload):
    digest=sha(encoded(payload))
    return sha(encoded([kind,context,digest]))[:32],digest

def receipt(private_dir,rid):
    if len(rid)!=32 or any(x not in '0123456789abcdef' for x in rid):raise ValueError('Invalid receipt id')
    folder=Path(private_dir)/rid
    for file in ('accepted.json','paused.json','request.json'):
        p=folder/file
        if p.is_file():return read(p)
    return None

def pause(folder,reason,possible_charge):
    row=dict(state=reason,active=True,possible_charge=possible_charge,
        request_id=folder.name,model=MODEL,provider='apiyi',slot=SLOT,at=time.time())
    put(folder/'paused.json',row)
    put(folder.parent/'run_blocked.json',row)
    raise AstraRunBlocked(f'Astra request held: {reason}; {folder.name}; no subsequent request sent')

def raise_if_paused(*dirs):
    for where in dirs:
        p=Path(where)/'run_blocked.json'
        if p.is_file():
            row=read(p)
            raise AstraRunBlocked('Run paused for '+str(row.get('request_id'))+': '+str(row.get('state')))

def accept(folder,body,raw,kind,wire_hash):
    origin=read(folder/'provider_reply.json')
    put(folder/'accepted.json',dict(request_id=folder.name,kind=kind,model=MODEL,
        provider=origin.get('provider','apiyi'),slot=origin.get('slot',SLOT),status=200,
        replayed=origin.get('replayed',False),prior_possible_charge=origin.get('prior_possible_charge',False),
        response_sha256=sha(raw),parsed_response_sha256=sha(raw),provider_response_id=body.get('id'),
        provider_payload_sha256=wire_hash,usage=body.get('usage'),at=time.time()))

def verify_body(body,parser):
    if not isinstance(body,dict) or body.get('model')!=MODEL:return False
    choices=body.get('choices')
    if not isinstance(choices,list) or not choices or not isinstance(choices[0],dict):return False
    choice=choices[0]
    if choice.get('finish_reason')!='stop' or not isinstance(choice.get('message'),dict):return False
    from decision.vlm import VLMDecisionClient
    return (isinstance(VLMDecisionClient._extract_json(body),dict) if parser=='json'
            else bool(VLMDecisionClient._extract_text(body)))

def _upstream(wire):
    return request_failover.send(RUNTIME,MODEL,wire,SLOT)

def deliver(payload,private_dir,kind,context,parser):
    if not isinstance(payload,dict) or payload.get('model')!=MODEL or not isinstance(payload.get('messages'),list):
        raise AstraRunBlocked('Unpinned request rejected before transport')
    # A run folder is the replay scope. Separate independent trials use separate folders.
    root=private(private_dir)
    rid,digest=key_for(context,kind,payload)
    folder=private(root/rid)
    fd=os.open(folder/'lock',os.O_WRONLY|os.O_CREAT|os.O_NOFOLLOW,0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX)
        req=folder/'request.json'
        if req.exists():
            prior=read(req)
            if prior.get('payload_sha256')!=digest or sha((folder/'request.body').read_bytes())!=digest:
                raise AstraRunBlocked('Durable model input does not match this call')
            if (folder/'paused.json').exists():raise AstraRunBlocked('Existing blocked receipt '+rid)
            if (folder/'accepted.json').is_file():
                raw=(folder/'response.body').read_bytes();header=read(folder/'accepted.json')
                if sha(raw)!=header.get('response_sha256') or not verify_body(json.loads(raw),parser):
                    raise AstraRunBlocked('Stored reply failed integrity validation '+rid)
                return json.loads(raw),folder
            if (folder/'provider_reply.json').is_file() and (folder/'response.body').is_file():
                recovered=read(folder/'provider_reply.json')
                raw=(folder/'response.body').read_bytes()
                if (recovered['http']==200 and sha(raw)==recovered['sha256'] and verify_body(json.loads(raw),parser)):
                    body=json.loads(raw)
                    accept(folder,body,raw,kind,prior['provider_payload_sha256'])
                    return body,folder
            pause(folder,'previous_delivery_unresolved',True)
        raise_if_paused(root)
        native=encoded(payload)
        outgoing=dict(payload)
        # Apply the same wire normalization as the earlier native GPT-4o broker.
        if outgoing.get('enable_thinking') is False:outgoing.pop('enable_thinking')
        outgoing['stream']=False
        wire=encoded(outgoing)
        put(folder/'request.body',native);put(folder/'provider_request.body',wire)
        put(req,dict(request_id=rid,kind=kind,parser=parser,model=MODEL,provider='apiyi',slot=SLOT,
            at=time.time(),payload_sha256=digest,messages_sha256=sha(encoded(payload['messages'])),
            provider_payload_sha256=sha(wire),context=context))
        try:
            with request_failover.bind(folder,kind,put) as provenance:
                status,_,body=_upstream(wire)
        except request_failover.APIyiReplyError as ex:
            raw=encoded(ex.body)
            put(folder/"response.body",raw)
            put(folder/"provider_reply.json",dict(http=ex.status,sha256=sha(raw),**provenance))
            pause(folder,"provider_http_"+str(ex.status)+"_after_delayed_retry",ex.status>=500 or ex.status==408)
        except pool._TransportError as ex:
            pause(folder,'outcome_unknown_'+str(ex.reason) if ex.delivered else 'not_delivered_'+str(ex.reason),bool(ex.delivered))
        except Exception as ex:
            pause(folder,'transport_error_'+type(ex).__name__,True)
        raw=encoded(body)
        put(folder/'response.body',raw)
        put(folder/'provider_reply.json',dict(http=status,sha256=sha(raw),**provenance))
        if status!=200:
            pause(folder,'provider_http_'+str(status),status>=500 or status==408)
        if not verify_body(body,parser):
            pause(folder,'unexpected_model_or_invalid_completion',True)
        accept(folder,body,raw,kind,sha(wire))
        return body,folder
    finally:os.close(fd)

def mapper_post(payload,private_dir,*,context=None):
    """Return the provider response body solely for an enabled Astra mapper caption."""
    try:
        return deliver(payload,private_dir,'mapper_caption',context or {},'text')[0]
    except AstraRunBlocked:raise
    except Exception as exc:raise AstraRunBlocked('Caption transport failed closed: '+type(exc).__name__) from exc

def make_client(previous_vlm_client,private_run_folder):
    """Make a new official client, preserving its sampling and trace settings. No generation or health probe."""
    old=previous_vlm_client
    client=type(old)(api_url=LOCAL_URL,api_key=PLACEHOLDER,model=MODEL,enabled=True,
        timeout=1230,trace_path=old.trace_path,image_dir=old.image_dir)
    client.max_tokens=old.max_tokens;client.json_mode=old.json_mode
    client._trace_context=dict(getattr(old,'_trace_context',{}) or {})
    home=private(private_run_folder);kind_state=ContextVar('astra_kind',default=('decision','json'))
    current=ContextVar('astra_receipt',default=None)
    def post(url,headers,json,timeout):
        kind,parser=kind_state.get()
        try:
            if not url.startswith(LOCAL_URL+'/'):raise AstraRunBlocked('Unexpected local request target')
            body,folder=deliver(json,home,kind,dict(getattr(client,'_trace_context',{}) or {}),parser)
            current.set(folder);rsp=requests.Response();rsp.status_code=200;rsp._content=encoded(body)
            return rsp
        except AstraRunBlocked:raise
        except Exception as exc:raise AstraRunBlocked('Upper transport failed closed: '+type(exc).__name__) from exc
    client._post_fn=post
    original_trace=client._trace
    @wraps(original_trace)
    def trace(kind,prompt,images,answer,parsed):
        original_trace(kind,prompt,images,answer,parsed)
        folder=current.get()
        if folder is None:return
        accepted=read(folder/'accepted.json')
        if sha(encoded(answer))!=accepted['response_sha256']:raise AstraRunBlocked('Upper trace differs from provider')
        link=dict(request_id=folder.name,broker_kind=accepted['kind'],native_kind=kind,
            call_id=f'{client._trace_session}:{client._trace_seq}',parsed_response_sha256=accepted['response_sha256'],
            user_prompt_sha256=sha(prompt.encode()))
        # Preserve original and independently resumed native trace links.
        path=folder/'trace_link.json'
        if path.is_file() and read(path)!=link:path=folder/f'trace_link_{sha(encoded(link))[:16]}.json'
        put(path,link)
    client._trace=trace
    def wrap(name,parser):
        original=getattr(client,name)
        @wraps(original)
        def invoke(*args,**kwargs):
            if name=='probe':kind='healthcheck'
            elif name=='chat_json':kind=kwargs.get('trace_kind',args[2] if len(args)>2 else 'decision')
            else:kind='text'
            t=kind_state.set((kind,parser));st=current.set(None)
            try:return original(*args,**kwargs)
            finally:current.reset(st);kind_state.reset(t)
        setattr(client,name,invoke)
    for name,parser in [('probe','json'),('chat_json','json'),('chat_text','text')]:wrap(name,parser)
    client._astra_private=home
    return client
