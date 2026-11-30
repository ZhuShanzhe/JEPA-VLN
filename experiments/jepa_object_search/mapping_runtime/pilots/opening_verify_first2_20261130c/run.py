"""Run two prospectively fixed native episodes, with a separately owned identical mapper."""
import argparse
import importlib.util
import inspect
import os
from pathlib import Path
import sys

D=Path(__file__).resolve().parent
RT=D.parents[1]
ROOT=RT.parent
sys.path.insert(0,str(RT/"batch"))
import paired as p

OLD=RT/"pilots/most_live_revisit_20261129"
BASE=RT/"batch/campaigns/native_20261115"
PANEL=RT/"pilots/jepa_round1_five_20261120/panel.json"
OUT=D/"comparison"
PORT=18629
ORDINALS=(1,21)

def mapper():
    spec=importlib.util.spec_from_file_location("comparison_mapping",OLD/"start_mapper.py")
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.D,m.PORT=D,PORT
    m.launch()


def engage():
    old=p.data(ROOT/"most_resume_align_20261130/candidate_spec.json")
    adapter=ROOT/"verify_pose_transfer_20261130c"
    modules={
        "verify_pose_transfer_20261130c":["trace_agent","agent","view_agent","scoring","worker","execution","pose_menu","routes"],
        "opening_memory_20261130c":["opening_agent","opening_memory"],
        "report_reverify_20261130c":["reverify_agent"],
        "claim_identity_20261130c":["claim_identity"],
        "claim_visual_20261130c":["localized","claim_visual"],
        "report_evidence_20261130":["identity_evidence","semantic","semantic_channel"],
        "explore_continue_20261130":["continue_agent","subquota_agent","coverage_route"],
        "verification_view_20261130c":["verification_ranker"],
        "detour_jepa_20261130":["detour_ranker"],
        "jepa_reid_v21/detector":["proposals","proposal_worker"]}
    files={str(ROOT/d/(stem+".py")) for d,names in modules.items() for stem in names}
    files.update(map(str,(PANEL,OLD/"start_mapper.py",D/"run.py")))
    weights={str(ROOT/"verification_view_20261130c/private_verification.pt")}
    weights.update(map(str,(ROOT/"private_sources").glob("**/weights/groundingdino_swint_ogc.pth")))
    assert p.digest(ROOT/"verification_view_20261130c/private_verification.pt")=="1225271c0c78b3ee9ea0ac1880fdda846e184ee0ba36c1c2eb24d67c9b630b5c"
    spec=dict(old,agent="trace_agent:TracedOpeningAndVerificationAgent",source=str(adapter/"trace_agent.py"),
              adapter_root=str(adapter),checkpoints=sorted(set(old["checkpoints"])|weights),config=sorted(set(old["config"])|files))
    sf=D/"spec.json"
    if sf.exists():assert p.data(sf)==spec
    else:p.write(sf,spec)
    if not OUT.exists():p.initialize(OUT,sf)
    lock=p.verify_lock(OUT)
    baseline=p.data(BASE/"lock.json")
    assert (BASE/"PAUSE").is_file()
    for key in ("model","protocol","episodes","panel_sha256","policy_commit","scene_files"):
        assert lock[key]==baseline[key],key
    env0=p.data(BASE/"mapping_settings.json")
    folder,environment=p.service(PORT)
    assert folder==RT/"runs"/p.data(D/"mapper_process.json")["run"]
    assert {**environment,"VGGT_SLAM_PORT":"18555"}==env0["environment"]
    assert p.capabilities(p.snapshot(PORT,drain=True))==env0["capabilities"]
    source=inspect.getsource(p.run_one)
    assert source.count("18555")==5
    ns=vars(p).copy()
    exec(compile(source.replace("18555",str(PORT)),"<native runner, dedicated mapping endpoint>","exec"),ns)
    selected={r["ordinal"]:r for r in p.data(PANEL)["rows"]}
    for ordinal in ORDINALS:
        item=selected[ordinal]
        row,=[r for r in lock["episodes"] if r["episode_id"]==item["episode_id"]]
        reference=p.accepted(BASE,baseline,"native",row)
        assert reference is not None and p.digest(p.data(Path(item["ref"]))["result"])==item["result_sha256"]
        print("START",ordinal,flush=True)
        print("ACCEPTED",ordinal,ns["run_one"](OUT,lock,"second",row),flush=True)
        assert p.accepted(OUT,lock,"second",row) is not None
    print("BOTH_RECEIPTS_VERIFIED",flush=True)


if __name__=="__main__":
    os.umask(0o077)
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=["mapper","run"])
    if ap.parse_args().mode=="mapper":mapper()
    else:
        with p.mutex(D/"panel.lock"):engage()
