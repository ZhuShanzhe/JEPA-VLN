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
    support=ROOT/'appearance_surface_20261203'
    for path in (support/'surface_mapper.py',support/'surface_agent.py',ROOT/'appearance_consensus_20261203/consensus_agent.py',ROOT/'native_pending_dispatch_20261203/pending_dispatch_agent.py',ROOT/'native_consistent_dispatch_20261203/consistent_dispatch_agent.py',ROOT/'native_consistent_dispatch_20261203/identity_evidence.py',HERE/'bound_review_agent.py',HERE/'learned_color_head.py',HERE/'color_head.json',ROOT/'legacy_source_recovery_20261203/restore_evidence.py'):
        assert hashlib.sha256(path.read_bytes()).hexdigest()==files[str(path.relative_to(ROOT))],path.name
    sys.path.insert(0,str(support))
    from surface_mapper import enable_surface_sidecar
    sys.path.insert(0,str(ROOT/'native_pending_dispatch_20261203'))
    from transport_receipts import verify_before_acceptance
    enable_surface_sidecar(campaign.runtime)
    campaign.HERE = HERE
    campaign.runtime.PORT = 18634
    with campaign.p.mutex(ROOT/'door_disambiguation_20261202/campaign.lock'), campaign.spare_native_gpu():
        trial_root = HERE/'trials/bound_review'
        previous = list(trial_root.glob('*/accepted.json'))
        if previous:
            assert len(previous) == 1
        else:
            trial = trial_root/uuid.uuid4().hex
            try:
                with verify_before_acceptance(campaign,trial,ROOT):
                    campaign.short_trial(32, 'bound_review', trial)
            except Exception as exc:
                campaign.p.write(trial/'quarantine.json', {'included_in_scores':False, 'error':type(exc).__name__})
                raise
