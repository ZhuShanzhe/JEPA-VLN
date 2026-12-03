"""Accept a branch only after the auxiliary client and gateway agree on every completed review."""
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch


KINDS = {'native_cue_select','native_cue_appearance','native_pending_review','native_pending_identity'}
PROFILE = 'project_review_475'


def verify(records, trace, model):
    project = [r for r in records if r.get('transport_profile')==PROFILE]
    success = [r for r in project if r['event']=='success']
    agent = [r for r in trace if r['kind'] in KINDS]
    if not all(r.get('ok') for r in agent):
        raise ValueError('Incomplete auxiliary agent reply')
    if not project or not all(
        r.get('attempt')==1 and r.get('status')==200 and r.get('model')==r.get('reported_model')==model
        and r.get('provider')=='apiyi' and r.get('review_kind') in KINDS for r in success
    ) or len(success)!=len(project):
        raise ValueError('Auxiliary gateway transport or model identity mismatch')
    if len({r['request_id'] for r in success})!=len(success):
        raise ValueError('Repeated or ambiguous auxiliary request')
    agent_kinds=Counter(r['kind'] for r in agent)
    ledger_kinds=Counter(r['review_kind'] for r in success)
    if agent_kinds!=ledger_kinds:
        raise ValueError(f'Auxiliary event counts differ: {agent_kinds} vs {ledger_kinds}')
    return dict(profiles=dict(Counter(r.get('transport_profile') for r in records if r['event']=='success')),
                observed_client_calls=dict(agent_kinds),billed_success_by_kind=dict(ledger_kinds))


@contextmanager
def verify_before_acceptance(campaign,folder,root):
    native_tail,native_write=campaign.p.tail,campaign.p.write
    window=[]
    def capture(path, offset):
        data=native_tail(path,offset)
        if Path(path)==campaign.GATEWAY:
            window[:]=[json.loads(line) for line in data.splitlines() if line.strip()]
        return data
    def record(path, obj):
        if Path(path)==folder/'accepted.json':
            trace=root/'mapping_runtime/runs'/obj['run_id']/'agent/vlm_calls.jsonl'
            rows=[json.loads(line) for line in trace.read_bytes().splitlines()]
            result=verify(window,rows,campaign.p.MODEL)
            native_write(folder/'transport_receipts.json',result)
        return native_write(path,obj)
    with patch.object(campaign.p,'tail',capture),patch.object(campaign.p,'write',record):
        yield
