"""Run old/new short branches sequentially with an isolated MOST-Nav mapper."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RT=ROOT/"mapping_runtime"
sys.path.insert(0,str(RT/"pilots/claim_fixed_five_20261201"))
import run as runtime
from mapper_gpu_lease import spare_native_gpu

p=runtime.p
runtime.PORT=18633
ORDER=(1,14,21,32,39)
GATEWAY=ROOT/"private_runtime/most_vlm/requests.jsonl"


def short_trial(ordinal,arm,folder):
    rid="breakpoint_"+uuid.uuid4().hex
    folder.mkdir(parents=True)
    m=folder/"mapper"
    runtime.launch_sidecar(m)
    try:
        with p.mutex(RT/"eval.lock"):
            start=p.offset(GATEWAY)
            command=["bash",str(HERE/"run.sh"),str(ordinal),arm,rid,str(folder)]
            with (folder/"run.log").open("x") as log:
                p_result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
            assert p_result.returncode==0
            payload=p.data(folder/"branch.json")
            assert payload["accepted"]
            after=p.snapshot(runtime.PORT,drain=True)
            gateway=[json.loads(line) for line in p.tail(GATEWAY,start).splitlines() if line.strip()]
            errors=[r for r in gateway if r.get("event") in ("timeout","failed","outcome_unknown","pool_exhausted")]
            logs=(folder/"run.log").read_text(errors="replace")
            assert not errors
            assert not re.search(r"Traceback|CUDA out of memory|CAPTION_BACKEND_UNAVAILABLE|API 不可用，回退确定性决策",logs,re.I)
            billed=[r for r in gateway if r.get("event")=="success"]
            assert len(billed)>=payload["gpt_decisions"]
            assert all(r.get("provider")=="apiyi" and r.get("model")==r.get("reported_model")==p.MODEL
                       and r.get("status")==200 for r in billed)
            p.write(folder/"accepted.json",dict(run_id=rid,result_sha=p.digest(folder/"branch.json"),
                                               verified_provider_calls=len(billed)))
    finally:
        runtime.close_sidecar(m)


def main():
    os.umask(0o077)
    target=HERE/"trials"
    freeze=p.data(ROOT/"persistent_revisit_20261201/freeze.json")
    for path in ("persistent_agent.py","view_worker.py"):
        assert p.digest(ROOT/"persistent_revisit_20261201"/path)==freeze["source_sha256"][path]
    with p.mutex(HERE/"campaign.lock"),spare_native_gpu():
        for n in ([int(i) for i in sys.argv[1:]] or ORDER):
            for arm in ("old","new"):
                previous=sorted((target/str(n)/arm).glob("*/accepted.json"))
                if previous:
                    assert len(previous)==1
                    continue
                folder=target/str(n)/arm/uuid.uuid4().hex
                print("starting",n,arm,flush=True)
                try:
                    short_trial(n,arm,folder)
                except Exception as exc:
                    p.write(folder/"quarantine.json",dict(error_type=type(exc).__name__,included_in_scores=False))
                    print("quarantined",n,arm,type(exc).__name__,flush=True)
                else:
                    print("accepted",n,arm,flush=True)


if __name__=="__main__":
    main()
