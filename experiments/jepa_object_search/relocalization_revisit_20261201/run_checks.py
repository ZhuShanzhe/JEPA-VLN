"""Keep archived receipts intact, using the same two breakpoints for each arm."""
import os
from pathlib import Path
import sys
import uuid

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"revisit_breakpoints_20261201"))
import campaign


def main():
    os.umask(0o077)
    campaign.HERE=HERE
    p=campaign.p
    with p.mutex(HERE/"campaign.lock"),campaign.spare_native_gpu():
        for n,arm in ((32,"previous"),) if "--white-control" in sys.argv else ((1,"visual"),(32,"visual")):
            attempts=HERE/"trials"/str(n)/arm
            if list(attempts.glob("*/accepted.json")):
                continue
            dest=attempts/uuid.uuid4().hex
            print("starting",n,arm,flush=True)
            try:
                campaign.short_trial(n,arm,dest)
            except Exception as exc:
                p.write(dest/"quarantine.json",dict(error_type=type(exc).__name__,included_in_scores=False))
                print("quarantined",n,arm,type(exc).__name__,flush=True)
            else:
                print("accepted",n,arm,flush=True)


if __name__=="__main__":
    main()
