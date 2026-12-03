"""One registered draw per previously correct target-5 mask in the accepted prior branch."""
import hashlib
import inspect
import json
import os
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OLD=ROOT/"native_cue_queue_20261203"
FIXED=[
    (232,238,17,"c11","811eae3ebf720d4151a7c2b56678ddae138ec2dd"),
    (235,241,15,"c14","ec92d40aca09b4c21a2e0ab0452bc58de41857b7"),
    (241,247,2,"c17","b19c37645469efd31abca7b892ba8a3469826687"),
    (247,253,2,"c26","9a4564b632e027ba10de9f9378b06b42a1007524")]
MODEL="gpt-4o-2024-11-20"
GATEWAY=ROOT/"private_runtime/most_vlm/requests.jsonl"


def read(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(x) for x in p.read_bytes().splitlines() if x.strip()]
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+"\n")
def sha(b):return hashlib.sha256(b).hexdigest()


def frozen_inputs():
    receipt,=(OLD/"trials/cue_queue").glob("*/accepted.json")
    assert read(receipt)["result_sha"]==sha(receipt.with_name("branch.json").read_bytes())
    run=ROOT/"mapping_runtime/runs"/read(receipt)["run_id"]/"agent"
    archive=lines(run/"vlm_calls.jsonl")
    props={p["candidate_id"]:p for p in read(receipt.with_name("decision_evidence_private.json"))["proposals"]}
    gui=read(receipt.with_name("cue_actual_masks_private.json"))
    cases=[]
    for source,review,mid,cid,signature in FIXED:
        c,=[x for x in archive if x["kind"]=="native_cue_commit" and x["context"]["step"]==review-1
            and any(i["label"]=="proposal_"+cid for i in x["images"])]
        original,=[i for i in c["images"] if i["label"]=="source_frame"]
        rgb=Path(original["saved_path"]).read_bytes()
        assert hashlib.sha1(rgb).hexdigest()==signature==original["sha1"]
        assert c["parsed_output"]["verdict"]=="REJECT" and c["context"]["source_step"]==source-1
        p=props[cid]
        assert p["frame_id"]==c["context"]["source_frame"] and gui[str(p["frame_id"])]["exact_overlay"]
        assert tuple(p["bbox"])==tuple(gui[str(p["frame_id"])]["masks"][str(mid)])
        panel,=[i for i in c["images"] if i["label"]=="proposal_"+cid]
        panel_bytes=Path(panel["saved_path"]).read_bytes()
        assert hashlib.sha1(panel_bytes).hexdigest()==panel["sha1"]
        cases.append((rgb,c["context"]["goal_text"],p,c["context"]["episode"],panel_bytes))
    return cases


def main():
    import color_hold_agent as production
    from color_hold_agent import build_appearance_review
    from decision.vlm import VLMDecisionClient
    os.umask(0o077)
    box=HERE/"fixed_color_private";box.mkdir(exist_ok=True)
    expected=os.environ["FROZEN_COLOR_SHA"]; assert sha((HERE/"color_hold_agent.py").read_bytes())==expected
    cases=frozen_inputs()
    appearance_sha={k:sha(inspect.getsource(getattr(production,k)).encode())
                    for k in ("raw_crop","decode","encode","build_appearance_review","usable_box")}
    gateway=VLMDecisionClient.from_env()
    assert gateway.enabled and gateway.model==MODEL
    gateway.set_trace_path(str(box/"calls.jsonl"));gateway.image_dir=str(box/"images")
    (box/"images").mkdir(exist_ok=True)
    # Refuse a repeated bill even if a previous attempt was interrupted.
    with (box/"started.json").open("x") as f:
        json.dump({"sha":expected,"source_actions":[x[0] for x in FIXED],
            "gateway_offset":GATEWAY.stat().st_size},f)
    records=[]
    for (source,review,mid,cid,_),(rgb,goal,p,episode,panel) in zip(FIXED,cases):
        prompt,images,crop=build_appearance_review(rgb,p["bbox"],goal,cid,goal_index=None,native_panel=panel)
        assert images[0][1]==rgb
        gateway.set_trace_context(episode=episode,step=review-1,source_step=source-1,
                                  source_frame=p["frame_id"],event="native_cue_appearance",goal_text=goal)
        before=len(lines(box/"calls.jsonl")) if (box/"calls.jsonl").exists() else 0
        answer=gateway.chat_json(prompt,images=images,trace_kind="native_cue_appearance")
        added=lines(box/"calls.jsonl")[before:]
        assert len(added)==1 and added[0]["kind"]=="native_cue_appearance"
        assert added[0]["ok"] and answer["verdict"] in ("ACCEPT","UNCERTAIN","REJECT")
        for i,(_,payload) in zip(added[0]["images"],images):
            assert hashlib.sha1(payload).hexdigest()==i["sha1"]
        assert len(added[0]["images"])==len(images)
        records.append(dict(source_action=source,mask_id=mid,prior="REJECT",updated=answer["verdict"]))
        write(box/"progress.json",records)
    start=read(box/"started.json")["gateway_offset"]
    with GATEWAY.open("rb") as f:
        f.seek(start);entries=[json.loads(l) for l in f if l.strip()]
    success=[r for r in entries if r.get("event")=="success"]
    assert len(success)==4 and all(r["provider"]=="apiyi" and r["reported_model"]==r["model"]==MODEL and r["status"]==200 for r in success)
    write(HERE/"fixed_color_summary.json",{"verified_calls":4,"provider":"apiyi","model":MODEL,"policy_sha256":expected,
        "appearance_function_sha256":appearance_sha,"rows":records,"scope":"All previously selected target-5 masks with IoU >=0.5. Each received one new independent draw. Frozen full RGB, selected mask identity and box. The evidence presentation and review instruction changed together. No navigation, reporting, or independence across houses is implied."})
    print(records,flush=True)


if __name__=="__main__":main()
