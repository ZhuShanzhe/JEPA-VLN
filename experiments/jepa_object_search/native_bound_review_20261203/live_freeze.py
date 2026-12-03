"""Freeze one opt-in policy against the previously accepted shared weights and native stack."""
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE=ROOT/'native_consistent_dispatch_20261203'
def main(policy_hash,transport_hash,identity_hash,color_source_hash,color_weights_hash):
    previous=json.loads((BASE/'live_freeze.json').read_bytes())
    manifest=dict(previous,reference_arm='color_hold',previous_policy='consistent_dispatch_halted_native_schema')
    manifest['files']={**previous['files'],f'{HERE.name}/bound_review_agent.py':policy_hash}
    p=HERE/'bound_review_agent.py'
    assert hashlib.sha256(p.read_bytes()).hexdigest()==policy_hash
    assert hashlib.sha256((BASE/'identity_evidence.py').read_bytes()).hexdigest()==identity_hash
    assert hashlib.sha256((ROOT/'native_pending_dispatch_20261203/review_transport.py').read_bytes()).hexdigest()==transport_hash
    audits={
        HERE/'learned_color_head.py':color_source_hash,
        HERE/'color_head.json':color_weights_hash,
        ROOT/'legacy_source_recovery_20261203/restore_evidence.py':'1c4ed82aeb195dc1a3fb57538f8a6f2fd3cceec4bd7c65125a1fffe15f889ecb',
        ROOT/'legacy_source_recovery_20261203/private/verified_prefix.json':'e3b94f7e0494d18b3045405a66c5cd732507c83cc8047330c7b292d0098015cc',
        ROOT/'legacy_source_recovery_20261203/private/verified_prefix.npz':'f5546b430796419eaf4609a2e7038ef6256440b211a7bb5b5f28acabde9cecfe',
    }
    for path,expected in audits.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected,path.name
        manifest['files'][str(path.relative_to(ROOT))]=expected
    for name in ['consistent_dispatch_agent.py','identity_evidence.py']:
        assert hashlib.sha256((BASE/name).read_bytes()).hexdigest()==manifest['files'][f'{BASE.name}/{name}']
    for name in ['bound_run.py','run.sh','live_launch.py']:
        manifest['files'][f'{HERE.name}/{name}']=hashlib.sha256((HERE/name).read_bytes()).hexdigest()
    dst=HERE/'live_freeze.json'
    if dst.exists():
        assert json.loads(dst.read_bytes())==manifest
    else:
        with dst.open('x') as stream:
            json.dump(manifest,stream,indent=2)


if __name__=='__main__':main(*sys.argv[1:])
