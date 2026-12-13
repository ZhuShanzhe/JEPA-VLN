"""Validate a hypothetical native restore offline, with no changes to the live runner."""
import os
import subprocess
import sys
import json
from pathlib import Path

from verify_release import (PAPER, ROOT, CP, LAUNCHER, ORIGINAL, SCENE, MAN,
                            digest, read, require, campaign, live_dependencies)


def original_arguments(lock):
    # The verified launcher delegates to mapping.server. Its signed parser exits
    # on --help before a MappingServer is constructed.
    rt = ROOT / "mapping_runtime"
    repo = ROOT / "private_sources/MOST-Nav"
    entry = repo / "mapping/server.py"
    require(lock["files"][str(entry)] == digest(entry), "unrecognized server source")
    require(lock["files"][str(LAUNCHER)] == digest(ORIGINAL), "unrecognized archival launcher")
    env = {k:os.environ[k] for k in ("HOME","PATH","LD_LIBRARY_PATH","LANG","LC_ALL")
           if k in os.environ}
    env.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_VISIBLE_DEVICES="",
               TORCH_HOME=str(rt/"weights/torch"), NAV_DEBUG_ROOT=str(PAPER/"maintenance"),
               NAV_RUN_ID="native_cli_check",
               PYTHONPATH=os.pathsep.join(map(str,(repo,rt/"probes",rt/"harness",
                                                    SCENE/"most_release/evaluation/main",
                                                    SCENE/"most_release"))))
    reply = subprocess.run([str(rt/"env/bin/python"),"-B",str(ORIGINAL),"--help"],cwd=repo,
                           env=env,stdin=subprocess.DEVNULL,universal_newlines=True,
                           capture_output=True,timeout=90)
    require(reply.returncode==0 and "VGGT-SLAM mapping server" in reply.stdout
            and "--port" in reply.stdout and "--submap-size" in reply.stdout,
            "archived launcher did not reach the expected CLI help")


def compare_layout(lock):
    repo = ROOT/"private_sources/MOST-Nav"
    runtime = ROOT/"mapping_runtime"
    directories = (
        SCENE/"most_release/evaluation", repo/"agents", repo/"mapping", repo/"decision",
        repo/"VGGT-SLAM/vggt_slam", runtime/"env_build/src/salad/salad",
        runtime/"env_build/src/VGGT_SPARK/vggt"
    )
    # Match the wildcard expansion in the unmodified paired.pinned_files.
    for directory in directories:
        actual={str(p) for p in directory.rglob("*.py")}
        expected={k for k in lock["files"] if k.endswith(".py") and Path(k).is_relative_to(directory)}
        require(actual==expected,"changed dynamic source inventory")
    frozen = runtime/"frozen_manyon"
    require({str(p) for p in frozen.glob("*/*.json")} ==
            {k for k in lock["files"] if Path(k).is_relative_to(frozen)}, "changed data inventory")


def check():
    require(ROOT.name=="jepa_object_search" and sys.version_info>=(3,11),
            "use the mapping environment for hashlib.file_digest")
    require(digest(MAN/"freeze.json")=="b3155fff69505eed204bcd92423bef54a6f0e1266281c4fac82ac3b6fb7c6576",
            "wrong archive manifest")
    lock=campaign()
    expected=lock["files"][str(LAUNCHER)]
    active=digest(LAUNCHER)
    require(active==expected or active==digest(PAPER/"release/legacy_18634/start_mapping.py"),
            "unrecognized active launcher")
    verified, local=live_dependencies(lock,False)
    require(digest(ORIGINAL)==expected and verified+1+local==len(lock["files"]), "incomplete static check")
    compare_layout(lock)
    original_arguments(lock)
    paired_path=ROOT/"mapping_runtime/batch/paired.py"
    require(digest(paired_path)==lock["files"][str(paired_path)], "control script mismatch")
    sys.path.insert(0,str(paired_path.parent))
    import paired
    require(Path(paired.__file__).resolve()==paired_path,"unexpected paired module")
    rows=paired.panel()
    require(rows==lock["episodes"] and paired.MODEL==lock["model"], "native panel mismatch")
    require(paired.scene_inventory()==lock["scene_files"],"scene file drift")
    paired.verify_weights()
    accepted=set()
    for row in rows:
        item=paired.accepted(CP,lock,"native",row)
        if item is not None:
            accepted.add(row["episode_id"])
    known={p.stem for p in (CP/"accepted/native").glob("*.json")}
    require(accepted==known,"unexpected acceptance directory entries")
    require(digest(LAUNCHER)==active and campaign()==lock, "active source or lock changed")
    return dict(offline_preflight="pass",launcher_help="pass",verified_static_files=verified+1,
                private_settings_not_opened=local, native_panel=len(rows),
                native_revalidated=len(accepted), remaining=len(rows)-len(accepted),
                scene_files=len(lock["scene_files"]), native_weights_verified=True,
                archival_sha256=expected, active_launcher_matches_lock=(active==expected),
                live_start_authorized=False, services_launched=0, api_calls=0)


if __name__=="__main__":
    print(json.dumps(check(),sort_keys=True,indent=2))
