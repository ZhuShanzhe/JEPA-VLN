"""Reserve the same mapper and store this comparison separately."""
import fcntl
import os
from pathlib import Path
import sys
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "revisit_breakpoints_20261201"))
import campaign


if __name__ == "__main__":
    os.umask(0o077)
    arm=sys.argv[1] if len(sys.argv)>1 else "trained_doors"
    assert arm in ("trained_doors","trained_execution","trained_feedback","tracked_control","verified_arrival")
    campaign.HERE = HERE
    with (HERE.parent / "door_disambiguation_20261202/campaign.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        folder = HERE / "trials" / arm
        if not list(folder.glob("*/accepted.json")):
            dest = folder / uuid.uuid4().hex
            with campaign.spare_native_gpu():
                try:
                    campaign.short_trial(32, arm, dest)
                except Exception as exc:
                    campaign.p.write(dest / "quarantine.json", dict(error_type=type(exc).__name__))
                    raise
                print("accepted",arm,flush=True)
