"""Freeze one opt-in policy against the previously accepted shared weights and native stack."""
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE=ROOT/'native_selection_route_20261203'
def main(policy_hash):
    previous=json.loads((BASE/'live_freeze.json').read_bytes())
    manifest=dict(previous,reference_arm='native_route')
    manifest['files']={**previous['files'],f'{HERE.name}/cue_queue_agent.py':policy_hash}
    p=HERE/'cue_queue_agent.py'
    assert hashlib.sha256(p.read_bytes()).hexdigest()==policy_hash
    for name in ['cue_run.py','run.sh','live_launch.py']:
        manifest['files'][f'{HERE.name}/{name}']=hashlib.sha256((HERE/name).read_bytes()).hexdigest()
    dst=HERE/'live_freeze.json'
    if dst.exists():
        assert json.loads(dst.read_bytes())==manifest
    else:
        with dst.open('x') as stream:
            json.dump(manifest,stream,indent=2)


if __name__=='__main__':main(sys.argv[1])
