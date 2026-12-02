"""Use the original 28-step clip and a clean mask-aware mapping service."""
import json
import os
from pathlib import Path
import sys
import uuid

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PREVIOUS=ROOT/'door_confidence_20261202'
ARM='mask_candidates'


def run(arm):
    sys.path.insert(0,str(ROOT/'revisit_breakpoints_20261201'))
    import campaign
    cfg=json.loads((PREVIOUS/'operating_thresholds.json').read_text())
    assert cfg==dict(low=.35,high=.905,confirm=.5,method='mean',max_reviews=3)
    assert set(json.loads((HERE/'frame_results.json').read_text()))=={'23','30'}
    campaign.HERE=HERE
    campaign.runtime.PORT=18634
    if arm=='full':
        gate=json.loads((HERE/'live_clip_results.json').read_bytes())
        assert gate['proceed_to_full'] and gate['official_new']==gate['independent_replay_new']>0
    root=HERE/'trials'/arm
    with campaign.p.mutex(ROOT/'door_disambiguation_20261202'/'campaign.lock'):
        if not list(root.glob('*/accepted.json')):
            dest=root/uuid.uuid4().hex
            with campaign.spare_native_gpu():
                try:
                    campaign.short_trial(32,arm,dest)
                except Exception as exc:
                    campaign.p.write(dest/'quarantine.json',dict(error_type=type(exc).__name__,included_in_scores=False))
                    raise


if __name__=='__main__':
    os.umask(0o077)
    if sys.argv[1:]==['audit']:
        sys.path.insert(0,str(PREVIOUS))
        from audit_live import main
        main(HERE/'trials'/ARM,PREVIOUS/'trials/confidence_tiers',HERE)
    elif sys.argv[1:] in (['run'],['full']):
        run('full' if sys.argv[1]=='full' else ARM)
    else:
        raise ValueError('expected run or audit')
