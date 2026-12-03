"""Freeze one opt-in policy against the previously accepted shared weights and native stack."""
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE=ROOT/'appearance_surface_20261203'
def main(policy_hash):
    previous=json.loads((BASE/'live_freeze.json').read_bytes())
    manifest=dict(previous,reference_arm='color_hold',previous_policy='surface_fixed_inputs_only')
    manifest['files']={**previous['files'],f'{HERE.name}/consensus_agent.py':policy_hash}
    p=HERE/'consensus_agent.py'
    assert hashlib.sha256(p.read_bytes()).hexdigest()==policy_hash
    for name in ['surface_mapper.py','surface_agent.py']:
        assert hashlib.sha256((BASE/name).read_bytes()).hexdigest()==manifest['files'][f'{BASE.name}/{name}']
    for name in ['consensus_run.py','run.sh','live_launch.py']:
        manifest['files'][f'{HERE.name}/{name}']=hashlib.sha256((HERE/name).read_bytes()).hexdigest()
    dst=HERE/'live_freeze.json'
    if dst.exists():
        assert json.loads(dst.read_bytes())==manifest
    else:
        with dst.open('x') as stream:
            json.dump(manifest,stream,indent=2)


if __name__=='__main__':main(*sys.argv[1:])
