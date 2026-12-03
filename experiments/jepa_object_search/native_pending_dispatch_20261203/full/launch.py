"""One-shot launch with a fresh mapping service, verifier and permanent trial ID."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
STAGE=HERE.parent
ROOT=STAGE.parent
sys.path.insert(0,str(ROOT/"revisit_breakpoints_20261201"))
import campaign
sys.path.insert(0,str(ROOT/"appearance_surface_20261203"))
from surface_mapper import enable_surface_sidecar
sys.path.insert(0,str(STAGE))
import transport_receipts


def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):
            h.update(b)
    return h.hexdigest()


def manifest():
    stage=json.loads((STAGE/"live_freeze.json").read_bytes())
    paths=dict(stage["files"])
    for src in ("pending_dispatch_agent.py","review_transport.py"):
        name=f"{STAGE.name}/{src}"
        assert name in paths
    paths[f"{STAGE.name}/transport_receipts.py"]=digest(STAGE/"transport_receipts.py")
    assert paths[f"{STAGE.name}/review_transport.py"]=="55272c9cce497ab3f7b6f7e4d5722562ea374647170450af0ea4d3fa932b155e"
    assert paths[f"{STAGE.name}/pending_dispatch_agent.py"]=="4c08564bedd215ab321aedc4b9528d154bae0576ba7307ac128bde093bf11dc1"
    for name in ("episode.py","run.sh","launch.py","start_once.py","audit.py","audit.sh","evidence_sources.py",
                 "full_protocol.json","native_replay_preflight.json"):
        p=HERE/name; paths[str(p.relative_to(ROOT))]=digest(p)
    for k,h in paths.items():
        assert digest(ROOT/k)==h,k
    return dict(source_sha256=paths,protocol_sha256=digest(HERE/"full_protocol.json"),
                max_attempts=1,initial_observations=0,initial_claims=0,ordinal=32,
                review_transport="project_review_475",finish="original",per_episode_budget=300)


def main(run):
    os.umask(0o077)
    proof=manifest(); frozen=HERE/"freeze.json"
    if not run:
        if frozen.exists():
            assert json.loads(frozen.read_bytes())==proof
        else:
            with frozen.open("x") as stream: json.dump(proof,stream,indent=2)
        print("Verified and froze",len(proof["source_sha256"]),"sources/configs")
        return
    assert json.loads(frozen.read_bytes())==proof
    enable_surface_sidecar(campaign.runtime)
    campaign.HERE=HERE
    campaign.runtime.PORT=18634
    with campaign.p.mutex(ROOT/"door_disambiguation_20261202/campaign.lock"),campaign.spare_native_gpu():
        slot=HERE/"trials"
        slot.mkdir(exist_ok=True)
        token=uuid.uuid4().hex
        with (HERE/"one_attempt.json").open("x") as stream:
            json.dump(dict(trial=token,freeze_sha256=digest(frozen)),stream)
        folder=slot/token
        try:
            strict=transport_receipts.verify
            def verify_window(records,trace,model):
                if not any(r.get("transport_profile")==transport_receipts.PROFILE for r in records) and not any(
                    r["kind"] in transport_receipts.KINDS for r in trace):
                    return dict(auxiliary_exercised=False,observed_client_calls={},billed_success_by_kind={},
                        profiles=dict(Counter(r.get("transport_profile","native") for r in records if r["event"]=="success")))
                return dict(strict(records,trace,model),auxiliary_exercised=True)
            with patch.object(transport_receipts,"verify",verify_window),transport_receipts.verify_before_acceptance(campaign,folder,ROOT):
                campaign.short_trial(32,"full",folder)
        except Exception as error:
            folder.mkdir(exist_ok=True)
            campaign.p.write(folder/"quarantine.json",dict(included_in_scores=False,error=type(error).__name__))
            if (folder/"episode_private.json").exists() and (folder/"executed_actions_private.json").exists():
                with (folder/"diagnostic_audit.log").open("x") as log:
                    subprocess.run(["bash",str(HERE/"audit.sh"),token],stdout=log,stderr=subprocess.STDOUT,check=False)
            raise
    cmd=["bash",str(HERE/"audit.sh"),token]
    with (folder/"audit.log").open("x") as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("freeze","run"));a=p.parse_args()
    main(a.action=="run")
