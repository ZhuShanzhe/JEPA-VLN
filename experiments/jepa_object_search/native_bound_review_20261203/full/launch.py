"""Bind the third policy to the already verified from-start benchmark and once-only launcher."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
STAGE=HERE.parent
ROOT=STAGE.parent
PREVIOUS=ROOT/"native_consistent_dispatch_20261203/full"
ORIGINAL=ROOT/"native_pending_dispatch_20261203/full"

spec=importlib.util.spec_from_file_location("previous_whole_launcher",PREVIOUS/"launch.py")
runtime=importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)
runtime.HERE=HERE
runtime.STAGE=STAGE


def full_manifest():
    data=json.loads((STAGE/"live_freeze.json").read_bytes())
    files=dict(data["files"])
    assert str((STAGE/"bound_review_agent.py").relative_to(ROOT)) in files
    for artifact in ('learned_color_head.py','color_head.json'):
        assert str((STAGE/artifact).relative_to(ROOT)) in files,artifact
    assert files["native_pending_dispatch_20261203/review_transport.py"]=="55272c9cce497ab3f7b6f7e4d5722562ea374647170450af0ea4d3fa932b155e"
    assert files["native_consistent_dispatch_20261203/consistent_dispatch_agent.py"]=="9c611a5ef1bdbb3c6394159159a06d335294ba850a8dec5638e20f8195189458"
    assert files["native_consistent_dispatch_20261203/identity_evidence.py"]=="474e8cc6e5ff9b47331d57a1ea7e1a4d6364ec9f6f5794a64f8260961e7eb6b4"
    helpers=[PREVIOUS/"launch.py",*(ORIGINAL/n for n in ("episode.py","audit.py","evidence_sources.py")),
             *(HERE/n for n in ("whole_scene.py","run.sh","launch.py","audit_run.py","full_protocol.json","native_replay_preflight.json"))]
    for f in helpers: files[str(f.relative_to(ROOT))]=runtime.digest(f)
    for f,h in files.items():assert runtime.digest(ROOT/f)==h,f
    for n in ("full_protocol.json","native_replay_preflight.json"):
        assert (HERE/n).read_bytes()==(ORIGINAL/n).read_bytes()
    return dict(source_sha256=files,max_attempts=1,scope="Single original episode, zero initial memory and previous official replay verified; native finish or 300 actions.")


if __name__=="__main__":
    os.umask(0o077)
    arg=argparse.ArgumentParser();arg.add_argument("action",choices=("freeze","start","run"));cmd=arg.parse_args().action
    runtime.freeze_manifest=full_manifest
    if cmd=="freeze":
        result=full_manifest()
        frozen=HERE/"freeze.json"
        if frozen.exists():
            assert json.loads(frozen.read_bytes())==result
        else:
            with frozen.open("x") as fp:json.dump(result,fp,indent=2)
        print("Frozen",len(result["source_sha256"]),"files")
    elif cmd=="start":
        assert (HERE/"freeze.json").is_file()
        with (HERE/"detached_launch.log").open("x") as log:
            process=subprocess.Popen([sys.executable,"-B",str(Path(__file__).resolve()),"run"],stdin=subprocess.DEVNULL,
                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
        with (HERE/"detached_process.json").open("x") as fp:json.dump(dict(pid=process.pid),fp)
        print(process.pid)
    else:runtime.run()
