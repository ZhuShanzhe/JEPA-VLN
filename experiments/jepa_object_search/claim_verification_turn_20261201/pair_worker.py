"""Use the actual observation worker for both trained heads; only the frozen checkpoint changes."""
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT/"verify_pose_transfer_20261130c"),str(ROOT/"verification_view_20261130c")]
import worker
from verification_ranker import VerificationRanker


def main(arm):
    assert arm in ("verification","direct")
    folder=ROOT/"verification_view_20261130c"
    checkpoint=folder/f"private_{arm}.pt"
    policy=json.loads((folder/"training.json").read_bytes())
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==policy["arms"][arm]["sha256"]
    with patch.object(worker,"VerificationRanker",lambda:VerificationRanker(checkpoint)):
        engine=worker.Worker()
    print("LIVE_READY",flush=True)
    for line in sys.stdin:
        message=json.loads(line)
        with np.load(message["path"]) as packet:
            assert set(packet.files)=={"rgb","depth","cells","map_pose","scale","ref_pose","ref_scale","ref_rgb","ref_depth","ref_anchor_xyz"}
            answer=engine.query(packet,message["meta"])
        print("LIVE_RESULT "+json.dumps(answer),flush=True)


if __name__=="__main__":main(sys.argv[1])
