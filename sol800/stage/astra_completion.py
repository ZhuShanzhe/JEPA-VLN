"""Keep the model pinned and hand complete strategic replies to native validation."""
from contextvars import ContextVar
import importlib.util
import json
from pathlib import Path
import re
import astra_profile as original

MAX_TOKENS=1200

def limit_field(payload):
    return "max_completion_tokens" if "max_completion_tokens" in payload else "max_tokens"

# A private module instance lets future clients extend the frozen transport without changing
# the original module imported by the active benchmark or rewriting its receipts.
_spec=importlib.util.spec_from_file_location('astra_scoped_completion_transport',Path(original.__file__))
_extended=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_extended)
_extended.AstraRunBlocked=original.AstraRunBlocked
_extended._upstream=lambda wire:original._upstream(wire)
_send=_extended.deliver
_strategic_request=ContextVar('strategic_request',default=False)
_strict_envelope=_extended.verify_body


def complete_text_reply(body,model):
    """Recognize a delivered response without interpreting it as a valid decision."""
    if not isinstance(body,dict) or body.get('model')!=model:
        return False
    choices=body.get('choices')
    if not isinstance(choices,list) or len(choices)!=1 or not isinstance(choices[0],dict):
        return False
    message=choices[0].get('message')
    content=message.get('content') if isinstance(message,dict) else None
    return choices[0].get('finish_reason')=='stop' and isinstance(content,str) and bool(content.strip())


def verify_envelope(body,parser):
    if _strict_envelope(body,parser):
        return True
    return parser=='json' and _strategic_request.get() and complete_text_reply(body,original.MODEL)


_extended.verify_body=verify_envelope

def require(ok,msg):
    if not ok:raise original.AstraRunBlocked(msg)

def inspect_length(private_dir,rid):
    require(isinstance(rid,str) and re.fullmatch('[a-f0-9]{32}',rid),'Invalid original receipt ID')
    root=Path(private_dir)
    require('length_1200' not in root.parts,'Only an original receipt can be recovered')
    base=root/rid
    for name in ('request.json','request.body','provider_request.body','provider_reply.json','response.body','paused.json'):
        require((base/name).is_file(),'Missing durable input or response: '+name)
    req=original.read(base/'request.json');payload=original.read(base/'request.body')
    wire=original.read(base/'provider_request.body');reply=original.read(base/'provider_reply.json')
    raw=(base/'response.body').read_bytes();body=json.loads(raw);pause=original.read(base/'paused.json')
    key,digest=original.key_for(req['context'],req['kind'],payload)
    require((key,req['request_id'],req['parser'],req['model'],req['provider'],req['slot'])==
            (rid,rid,'json',original.MODEL,'apiyi',3),'Unexpected model, identity, provider or non-JSON protocol')
    require(pause.get('request_id')==rid and pause.get('state')=='unexpected_model_or_invalid_completion',
            'Unknown delivery, quota and other failures are ineligible for a larger reply')
    require(reply['http']==200 and original.sha(raw)==reply['sha256'] and body.get('model')==original.MODEL,
            'Missing authenticated, matching-model HTTP 200 result')
    require(req['payload_sha256']==digest and req['messages_sha256']==original.sha(original.encoded(payload['messages']))
            and req['provider_payload_sha256']==original.sha((base/'provider_request.body').read_bytes())
            and wire['messages']==payload['messages'] and wire['model']==payload['model']==original.MODEL,
            'Receipt/input hashes disagree')
    choices=body.get('choices') or []
    require(len(choices)==1 and choices[0].get('finish_reason')=='length'
            and isinstance(choices[0].get('message'),dict),
            'Completion has no explicit provider output-length stop')
    limit=limit_field(payload)
    require(type(payload.get(limit)) is int and 0<payload[limit]<MAX_TOKENS and
            wire.get(limit)==payload[limit] and not ({'max_tokens','max_completion_tokens'}- {limit}) & wire.keys(),
            'Original output limit is not eligible')
    return req,payload,body

def _winner(root,rid,req,payload):
    original_dir=root/rid
    expanded=dict(payload,**{limit_field(payload):MAX_TOKENS})
    winner,_=original.key_for(req['context'],req['kind'],expanded)
    new_dir=root/'length_1200'/rid/winner
    linked=original.read(original_dir/'length_resolution.json')
    require(linked['original_id']==rid and linked['winner_id']==winner and linked['messages_sha256']==req['messages_sha256'],
            'Original/expanded receipt linkage mismatch')
    require(original.read(new_dir/'request.body')==expanded and original.read(new_dir/'provider_request.body')==
            dict(original.read(original_dir/'provider_request.body'),**{limit_field(payload):MAX_TOKENS}),
            'The replacement changed more than the output allowance')
    raw=(new_dir/'response.body').read_bytes();body=json.loads(raw)
    require(original.sha(raw)==linked['winner_response_sha256']==original.read(new_dir/'accepted.json')['response_sha256']
            and original.verify_body(body,'json'),'No verified replacement JSON')
    return body,new_dir

def resolve_length(private_dir,rid):
    """Explicitly send/recover the sole eligible replacement, returning the provider body."""
    root=Path(private_dir);req,payload,body=inspect_length(root,rid)
    if (root/rid/'length_resolution.json').exists():return _winner(root,rid,req,payload)[0]
    # Keep independent active holds binding. A separate authorized tariff or quota retry cannot be inferred here.
    hold=root/'run_blocked.json'
    require(hold.is_file() and original.read(hold).get('request_id')==rid,'Another run hold has priority')
    expanded=dict(payload,**{limit_field(payload):MAX_TOKENS})
    # The nested namespace is fixed for this original receipt. Its frozen transport handles concurrent callers
    # with flock and never repeats a submitted request without a complete receipt.
    result,new_dir=original.deliver(expanded,root/'length_1200'/rid,req['kind'],req['context'],'json')
    require(original.read(new_dir/'provider_request.body')==dict(original.read(root/rid/'provider_request.body'),**{limit_field(payload):MAX_TOKENS}),
            'Provider request altered outside output budget')
    original.put(root/rid/'length_resolution.json',dict(original_id=rid,winner_id=new_dir.name,
        original_response_sha256=original.sha(original.encoded(body)),original_max_tokens=payload[limit_field(payload)],new_max_tokens=MAX_TOKENS,
        messages_sha256=req['messages_sha256'],original_provider_payload_sha256=req['provider_payload_sha256'],
        winner_provider_payload_sha256=original.read(new_dir/'request.json')['provider_payload_sha256'],
        winner_response_sha256=original.sha(original.encoded(result)),kind=req['kind'],model=original.MODEL))
    return _winner(root,rid,req,payload)[0]

def raise_if_paused(*dirs):
    for folder in map(Path,dirs):
        marker=folder/'run_blocked.json'
        if not marker.is_file():continue
        # Multiple native clients may have finished at the same time. A resolved length receipt
        # must not hide another observation with an unknown charge or a native validation failure.
        eligible_files=list(folder.glob('*/paused.json'))
        active=original.read(marker).get('request_id')
        require(any(p.parent.name==active for p in eligible_files),'Run hold has no verifiable receipt')
        for paused in eligible_files:
            rid=paused.parent.name
            require((paused.parent/'length_resolution.json').is_file(),'Existing blocked receipt '+rid)
            req,input_,_=inspect_length(folder,rid);_winner(folder,rid,req,input_)

def deliver(payload,root,kind,context,parser):
    token=_strategic_request.set(kind=='decision')
    try:
        try:
            body,folder=_send(payload,root,kind,context,parser)
            if kind=='decision' and parser=='json' and not _strict_envelope(body,parser):
                original.put(folder/'native_decision_rejected_format.json',dict(model=original.MODEL))
            return body,folder
        except original.AstraRunBlocked as initial:
            rid,_=original.key_for(context,kind,payload)
            try:req,previous,_=inspect_length(root,rid)
            except original.AstraRunBlocked:raise initial
            require(previous==payload and parser=='json' and kind==req['kind'],'Native request does not match original')
            resolve_length(root,rid)
            return _winner(Path(root),rid,req,payload)
    finally:
        _strategic_request.reset(token)

_extended.raise_if_paused=raise_if_paused
_extended.deliver=deliver
make_client=_extended.make_client
