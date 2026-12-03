"""Run exactly one accepted continuation; keep engineer retries and receipts separate."""
from pathlib import Path
import os
import sys
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'revisit_breakpoints_20261201'))
import campaign


if __name__ == '__main__':
    os.umask(0o077)
    import hashlib
    import json
    files=json.loads((HERE/'live_freeze.json').read_bytes())['files']
    for name in ('surface_mapper.py','surface_agent.py'):
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==files[f'{HERE.name}/{name}'],name
    from surface_mapper import enable_surface_sidecar
    enable_surface_sidecar(campaign.runtime)
    campaign.HERE = HERE
    campaign.runtime.PORT = 18634
    with campaign.p.mutex(ROOT/'door_disambiguation_20261202/campaign.lock'), campaign.spare_native_gpu():
        trial_root = HERE/'trials/surface'
        previous = list(trial_root.glob('*/accepted.json'))
        if previous:
            assert len(previous) == 1
        else:
            trial = trial_root/uuid.uuid4().hex
            try:
                campaign.short_trial(32, 'surface', trial)
            except Exception as exc:
                campaign.p.write(trial/'quarantine.json', {'included_in_scores':False, 'error':type(exc).__name__})
                raise
