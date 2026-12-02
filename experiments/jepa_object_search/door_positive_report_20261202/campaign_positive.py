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
    first_action = int(sys.argv[1])
    budget = int(sys.argv[2]) if len(sys.argv) > 2 else 28
    assert 1 <= first_action <= 273
    assert budget in (1, 28)
    os.environ["DOOR_POSITIVE_CUT"] = str(first_action - 1)
    os.environ["DOOR_POSITIVE_BUDGET"] = str(budget)
    arm = f"report_{first_action}" if budget == 28 else f"report_{first_action}_one"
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
                else:
                    print("accepted", arm, flush=True)
