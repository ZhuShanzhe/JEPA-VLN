"""Freeze one opt-in policy against the previously accepted shared weights and native stack."""
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE=ROOT/'native_pending_dispatch_20261203'
def main(policy_hash,transport_hash,identity_hash):
    previous=json.loads((BASE/'live_freeze.json').read_bytes())
    manifest=dict(previous,reference_arm='color_hold',previous_policy='pending_dispatch_accepted_mixed_identity')
    manifest['files']={**previous['files'],f'{HERE.name}/consistent_dispatch_agent.py':policy_hash}
    p=HERE/'consistent_dispatch_agent.py'
    assert hashlib.sha256(p.read_bytes()).hexdigest()==policy_hash
    assert hashlib.sha256((HERE/'identity_evidence.py').read_bytes()).hexdigest()==identity_hash
    manifest['files'][f'{HERE.name}/identity_evidence.py']=identity_hash
    assert hashlib.sha256((BASE/'review_transport.py').read_bytes()).hexdigest()==transport_hash
    for name in ['pending_dispatch_agent.py','transport_receipts.py']:
        assert hashlib.sha256((BASE/name).read_bytes()).hexdigest()==manifest['files'][f'{BASE.name}/{name}']
    for name in ['consistent_run.py','run.sh','live_launch.py']:
        manifest['files'][f'{HERE.name}/{name}']=hashlib.sha256((HERE/name).read_bytes()).hexdigest()
    dst=HERE/'live_freeze.json'
    if dst.exists():
        assert json.loads(dst.read_bytes())==manifest
    else:
        with dst.open('x') as stream:
            json.dump(manifest,stream,indent=2)


if __name__=='__main__':main(*sys.argv[1:])
