"""Seven preregistered native candidate reviews. Never load semantic labels into the model."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
PREVIOUS=ROOT/"native_color_hold_20261203"
sys.path.insert(0,str(PREVIOUS))
import fixed_appearance as old


def extras():
    r,=(old.OLD/"trials/cue_queue").glob("*/accepted.json")
    assert old.read(r)["result_sha"]==old.sha(r.with_name("branch.json").read_bytes())
    source=ROOT/"mapping_runtime/runs"/old.read(r)["run_id"]/"agent/vlm_calls.jsonl"
    props={p["candidate_id"]:p for p in old.read(r.with_name("decision_evidence_private.json"))["proposals"]}
    cases=[]
    for cid,source_sig,panel_sig,mid,kind in [
        ("c7","3b6123a28a94748c90775059ea282efe349f4e0a","f98eeb8fd1e07de4d93a8fca9a41a5c614e4da4e",2,"other_door_instance"),
        ("c13","ec92d40aca09b4c21a2e0ab0452bc58de41857b7","76838fa065baffaa0f1d515933da4e5cf7243110",2,"natural_wrong_category_wall")]:
        row,=[t for t in old.lines(source) if t["kind"]=="native_cue_commit" and any(
            i["label"]=="proposal_"+cid for i in t["images"])]
        imgs={i["label"]:Path(i["saved_path"]).read_bytes() for i in row["images"]}
        rgb=imgs["source_frame"];panel=imgs["proposal_"+cid]
        assert hashlib.sha1(rgb).hexdigest()==source_sig and hashlib.sha1(panel).hexdigest()==panel_sig
        ctx=row["context"];p=props[cid]
        cases.append((kind,mid,ctx["source_step"]+1,(rgb,ctx["goal_text"],p,ctx["episode"],panel)))
    return cases


def samples():
    true=[("task_target_door",mid,action,row) for (action,_,mid,_,_),row in zip(old.FIXED,old.frozen_inputs())]
    rgb,_,proposal,episode,panel=true[0][-1]
    return true+extras()+[("counterfactual_goal_bright_blue",true[0][1],true[0][2],
        (rgb,"Find exactly three bright blue doors.",proposal,episode,panel))]


def run():
    from tolerance_agent import build_appearance_review, apply_appearance_verdict
    from decision.vlm import VLMDecisionClient
    os.umask(0o077)
    box=HERE/"rechecks_private";box.mkdir(exist_ok=True)
    sha=old.sha((HERE/"tolerance_agent.py").read_bytes())
    assert sha==os.environ["FROZEN_TOLERANCE_SHA"]
    previous=old.read(PREVIOUS/"fixed_color_summary.json")
    prior={(r["source_action"],r["mask_id"]):r["updated"] for r in previous["rows"]}
    client=VLMDecisionClient.from_env()
    assert client.enabled and client.model==old.MODEL
    client.set_trace_path(str(box/"calls.jsonl"));client.image_dir=str(box/"images")
    (box/"images").mkdir(exist_ok=True)
    records=[];prepared=[]
    for kind,mid,action,(rgb,goal,p,episode,panel) in samples():
        prompt,imgs,rect=build_appearance_review(rgb,p["bbox"],goal,p["candidate_id"],goal_index=None,native_panel=panel)
        assert imgs[0][1]==rgb and len(VLMDecisionClient._image_parts(imgs))==len(imgs)
        prepared.append((kind,mid,action,p,episode,goal,prompt,imgs))
    assert len(prepared)==7
    start=old.GATEWAY.stat().st_size
    with (box/"registered.json").open("x") as f:
        json.dump({"sha256":sha,"gateway_offset":start,"ordered_samples":[{
              "kind":k,"mask_id":mid,"source_action":a,"request_sha":old.sha(prompt.encode()),
              "image_sha":[old.sha(b) for _,b in imgs]} for k,mid,a,p,e,g,prompt,imgs in prepared]},f)
    for seq,(kind,mid,action,p,episode,goal,prompt,imgs) in enumerate(prepared,1):
        client.set_trace_context(episode=episode,source_step=action-1,source_frame=p["frame_id"],step=action-1,
            event="native_cue_appearance",goal_text=goal)
        answer=client.chat_json(prompt,images=imgs,trace_kind="native_cue_appearance")
        call,=old.lines(box/"calls.jsonl")[seq-1:]
        assert call["ok"] and isinstance(answer,dict)
        assert [(i["label"],i["sha1"]) for i in call["images"]]==[(name,hashlib.sha1(b).hexdigest()) for name,b in imgs]
        effective=apply_appearance_verdict(answer)
        assert effective.get("verdict") in ("ACCEPT","UNCERTAIN","REJECT")
        records.append(dict(case=kind,source_action=action,mask_id=mid,
            prior=(prior[(action,mid)] if kind=="task_target_door" else "ACCEPT" if kind=="other_door_instance" else None),
            effective=effective["verdict"],raw_model_verdict=answer.get("verdict"),
            object_type=answer.get("object_type"),color_relation=answer.get("color_relation"),
            other_attributes=answer.get("other_attributes")))
        old.write(box/"effective_partial.json",records)
    with old.GATEWAY.open("rb") as fp:
        fp.seek(start)
        journal=[json.loads(l) for l in fp if l.strip()]
    succeeded=[r for r in journal if r.get("event")=="success"]
    assert len(succeeded)==7 and all(r["provider"]=="apiyi" and r["reported_model"]==r["model"]==old.MODEL and r["status"]==200 for r in succeeded)
    old.write(HERE/"registered_rechecks_public.json",dict(verified_calls=7,provider="apiyi",model=old.MODEL,
        source_sha256=sha,shared_functions={f.__name__:old.sha(inspect.getsource(f).encode())
            for f in [build_appearance_review,apply_appearance_verdict]},rows=records,
        controls="The second comparison source matches a real wall. The previously falsely registered door is a different instance and its unmarked color is not a negative label. The bright-blue instruction is counterfactual on a fixed real target image; no recolored image was used.",
        selection="Four previously verified masks for one target door, the previously reported non-target door, the earliest audited wall mask with >=99% semantic wall purity (same source as the second positive), and the first positive mask with a counterfactual instruction. One draw per case."))
    print(records)


if __name__=="__main__":run()
