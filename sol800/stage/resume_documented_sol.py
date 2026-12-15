"""Use documented Chat Completions fields after the interrupted Sol review."""

from hashlib import sha256
import json
from pathlib import Path


STAGE=Path(__file__).resolve().parent
OUT=STAGE/'trial19'


def documented(payload):
    out=dict(payload)
    out.pop('temperature',None)
    if 'max_tokens' in out:
        out['max_completion_tokens']=out.pop('max_tokens')
    return out


def wire(encode,payload):
    normalized=dict(payload)
    if normalized.get('enable_thinking') is False:
        normalized.pop('enable_thinking')
    normalized['stream']=False
    return encode(normalized)


def install(client,transport):
    old_post=client._post_fn
    assert client.model=='gpt-6.2-sol'

    def post(url,headers,json,timeout):
        if (OUT/'start_live.json').is_file():
            json=documented(json)
        return old_post(url,headers,json,timeout)

    client._post_fn=post
    return client
