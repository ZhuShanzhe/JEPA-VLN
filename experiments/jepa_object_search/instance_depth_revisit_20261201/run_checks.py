"""Run only the requested frozen breakpoints and preserve every receipt."""
import fcntl
import os
from pathlib import Path
import sys
import uuid

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"revisit_breakpoints_20261201"))
import campaign


def run():
    p=campaign.p
    with campaign.spare_native_gpu():
        for ordinal in map(int,sys.argv[1:] or (32,1)):
            arm="guarded_inputs"
            attempts=HERE/"trials"/str(ordinal)/arm
            if list(attempts.glob("*/accepted.json")):
                continue
            dest=attempts/uuid.uuid4().hex
            print("starting",ordinal,arm,flush=True)
            try:
                campaign.short_trial(ordinal,arm,dest)
            except Exception as exc:
                p.write(dest/"quarantine.json",dict(error_type=type(exc).__name__,included_in_scores=False))
                print("quarantined",ordinal,type(exc).__name__,flush=True)
            else:
                print("accepted",ordinal,arm,flush=True)


if __name__=="__main__":
    os.umask(0o077)
    campaign.HERE=HERE
    with (HERE/"campaign.lock").open("a+b") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run()
