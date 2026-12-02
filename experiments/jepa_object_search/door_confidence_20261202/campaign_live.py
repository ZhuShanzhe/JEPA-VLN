"""Run the frozen 28-action clip in the shared map service's experiment slot."""
import json
import os
from pathlib import Path
import sys
import uuid

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'revisit_breakpoints_20261201'))
import campaign


if __name__=='__main__':
    os.umask(0o077)
    assert json.loads((HERE/'operating_thresholds.json').read_text())==dict(
        low=.35,high=.905,confirm=.5,method='mean',max_reviews=3)
    campaign.HERE=HERE
    root=HERE/'trials'/'confidence_tiers'
    with campaign.p.mutex(HERE.parent/'door_disambiguation_20261202'/'campaign.lock'):
        if not list(root.glob('*/accepted.json')):
            dest=root/uuid.uuid4().hex
            with campaign.spare_native_gpu():
                try:
                    campaign.short_trial(32,'confidence_tiers',dest)
                except Exception as exc:
                    campaign.p.write(dest/'quarantine.json',dict(error_type=type(exc).__name__,included_in_scores=False))
                    raise
