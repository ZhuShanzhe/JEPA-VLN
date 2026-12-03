"""Freeze, start once detached, and audit the full from-start trial on the data disk."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import uuid

HERE=Path(__file__).resolve().parent
STAGE=HERE.parent
ROOT=STAGE.parent
BASE=ROOT/"native_pending_dispatch_20261203"
sys.path[:0]=[str(BASE),str(ROOT/"revisit_breakpoints_20261201"),str(ROOT/"appearance_surface_20261203")]
import campaign
import transport_receipts
from surface_mapper import enable_surface_sidecar


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as fp:
        for b in iter(lambda:fp.read(8<<20),b""):h.update(b)
    return h.hexdigest()


def freeze_manifest():
    model=json.loads((STAGE/"live_freeze.json").read_bytes())
    hashes=dict(model["files"])
    assert f"{STAGE.name}/consistent_dispatch_agent.py" in hashes and f"{STAGE.name}/identity_evidence.py" in hashes
    assert hashes[f"{BASE.name}/review_transport.py"]=="55272c9cce497ab3f7b6f7e4d5722562ea374647170450af0ea4d3fa932b155e"
    for p in [*(BASE/"full"/n for n in ("episode.py","audit.py","evidence_sources.py")),
              *(HERE/n for n in ("whole_scene.py","run.sh","launch.py","audit_run.py","full_protocol.json","native_replay_preflight.json"))]:
        hashes[str(p.relative_to(ROOT))]=digest(p)
    for k,h in hashes.items():assert digest(ROOT/k)==h,k
    assert (HERE/"full_protocol.json").read_bytes()==(BASE/"full/full_protocol.json").read_bytes()
    return dict(max_attempts=1,source_sha256=hashes,scope="One original episode, fresh policy and map, official 300-step maximum and native finish.")


def verify_window(original):
    def verify(records,trace,model):
        if not any(r.get("transport_profile")==transport_receipts.PROFILE for r in records) and not any(
                r["kind"] in transport_receipts.KINDS for r in trace):
            return dict(auxiliary_exercised=False,billed_success_by_kind={},observed_client_calls={},
                        profiles=dict(Counter(r.get("transport_profile","native") for r in records if r["event"]=="success")))
        return dict(original(records,trace,model),auxiliary_exercised=True)
    return verify


def run():
    frozen=HERE/"freeze.json"
    assert json.loads(frozen.read_bytes())==freeze_manifest()
    campaign.HERE=HERE
    campaign.runtime.PORT=18634
    enable_surface_sidecar(campaign.runtime)
    token=uuid.uuid4().hex; folder=HERE/"trials"/token
    with campaign.p.mutex(ROOT/"door_disambiguation_20261202/campaign.lock"), campaign.spare_native_gpu():
        with (HERE/"attempt.json").open("x") as stream:json.dump(dict(trial=token,freeze=digest(frozen)),stream)
        try:
            with patch.object(transport_receipts,"verify",verify_window(transport_receipts.verify)),transport_receipts.verify_before_acceptance(campaign,folder,ROOT):
                campaign.short_trial(32,"full",folder)
        except Exception as exc:
            folder.mkdir(parents=True,exist_ok=True)
            campaign.p.write(folder/"quarantine.json",dict(included_in_scores=False,error=type(exc).__name__))
            if (folder/"branch.json").exists():
                with (folder/"diagnostic_audit.log").open("x") as log:
                    subprocess.run(["bash",str(HERE/"run.sh"),"audit",token],stdout=log,stderr=subprocess.STDOUT)
            raise
    with (folder/"official_audit.log").open("x") as log:
        subprocess.run(["bash",str(HERE/"run.sh"),"audit",token],stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":
    os.umask(0o077)
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("freeze","start","run"));a=p.parse_args()
    if a.mode=="freeze":
        content=freeze_manifest()
        stable=HERE/"freeze.json"
        if stable.exists() and json.loads(stable.read_bytes())!=content:
            if (HERE/"attempt.json").exists() or (HERE/"detached_process.json").exists() or (HERE/"detached_launch.log").exists():
                raise ValueError("Cannot refreeze after launch")
            archived=HERE/"prior_freezes"/(digest(stable)+".json")
            archived.parent.mkdir(exist_ok=True)
            if not archived.exists():
                with archived.open("xb") as stream:stream.write(stable.read_bytes())
            assert archived.read_bytes()==stable.read_bytes()
            pending=stable.with_suffix(".next")
            pending.write_text(json.dumps(content,indent=2))
            pending.replace(stable)
        elif not stable.exists():
            with (HERE/"freeze.json").open("x") as stream:json.dump(content,stream,indent=2)
        print("Frozen",len(content["source_sha256"]),"files")
    elif a.mode=="start":
        assert (HERE/"freeze.json").is_file()
        with (HERE/"detached_launch.log").open("x") as log:
            child=subprocess.Popen([sys.executable,"-B",str(Path(__file__).resolve()),"run"],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
        with (HERE/"detached_process.json").open("x") as out:json.dump(dict(pid=child.pid),out)
        print(child.pid)
    else:run()
