"""Apply the final navigation scorer to unchanged archived visual requests and responses."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
V2 = HERE.parent / "appearance_surface_20261203"
sys.path.insert(0,str(V2))
from surface_samples import frozen_samples, old
from surface_agent import apply_surface_verdict, build_surface_review
sys.path.insert(0,str(V2))
import lighting_controls
assert Path(lighting_controls.__file__).resolve().parent==V2


def source_rows():
    previous = old.read(V2/"surface_rechecks_public.json")["rows"]
    plan = old.read(V2/"surface_private/started.json")["requests"]
    logs = old.lines(V2/"surface_private/calls.jsonl")
    cases, _ = frozen_samples()
    assert len(previous)==len(logs)==len(plan)==len(cases)==9
    for sample, entry, outcome, log in zip(cases,plan,previous,logs):
        kind, mid, action, rgb, goal, prop, episode, panel, mask = sample
        assert (kind,mid,action)==(entry["case"],entry["mask_id"],entry["source_action"])
        assert (kind,mid,action)==(outcome["case"],outcome["mask_id"],outcome["source_action"])
        prompt,images,_,measure = build_surface_review(rgb,prop["bbox"],goal,prop["candidate_id"],
                                                   prop.get("goal_index"),panel,mask)
        yield (kind,action,mid,mask,images,prompt,measure,log,entry["request_sha"] if "request_sha" in entry else
               entry["prompt_sha"],entry["image_sha"],outcome["effective"])
    modified = old.read(V2/"lighting_results.json")["cases"]
    plan = old.read(V2/"lighting_private/registered.json")["inputs"]
    logs = old.lines(V2/"lighting_private/calls.jsonl")
    cases, episode, action, fid, goal = lighting_controls.prepare()
    assert len(modified)==len(plan)==len(logs)==len(cases)==3
    mask_archive,=(old.OLD/"trials/cue_queue").glob("*/cue_actual_masks_private.npz")
    mask_id=old.FIXED[2][2]
    with np.load(mask_archive) as archive:
        mask=archive[f"{fid}_{mask_id}"].astype(bool)
    for case, entry, outcome, log in zip(cases,plan,modified,logs):
        name, expected, prompt, images, measure=case
        assert [name,expected]==entry[:2] and name==outcome["intervention"]
        yield name,action,mask_id,mask,images,prompt,measure,log,entry[2],entry[3],outcome["effective"]


def run(check_only, policy_sha):
    rows = []
    if not check_only:
        from consensus_agent import consensus_profile, apply_consensus_verdict
        assert old.sha((HERE/"consensus_agent.py").read_bytes())==policy_sha
    for k,action,mid,mask,images,prompt,measure,log,registered_prompt,registered_images,prior in source_rows():
        assert measure["mask_valid"] and measure["n_selected"]==int(mask.sum())
        assert old.sha(prompt.encode())==registered_prompt
        assert [old.sha(b) for _,b in images]==registered_images
        assert log["model"]==old.MODEL and log["ok"] and log["kind"]=="native_cue_appearance"
        assert log["prompt"]==prompt and len(log["images"])==len(images)==3
        for (label, b), traced in zip(images,log["images"]):
            assert label==traced["label"] and b==Path(traced["saved_path"]).read_bytes()
            assert hashlib.sha1(b).hexdigest()==traced["sha1"]
        raw=log["parsed_output"]
        assert isinstance(raw,dict) and apply_surface_verdict(raw,measure)["verdict"]==prior
        record=dict(case=k,source_action=action,mask_id=mid,previous=prior)
        if not check_only:
            profile=consensus_profile(images[0][1],mask,measure)
            decision=apply_consensus_verdict(raw,measure,profile)
            record.update(updated=decision["verdict"],overridden=decision.get("consensus_override",False))
        rows.append(record)
    assert len(rows)==12
    if check_only:
        print("Verified all archived prompts, image bytes, original parsed responses and earlier decisions:",len(rows))
        return
    check=old.read(HERE/"interface_checks.json")
    old.write(HERE/"fixed_answers_public.json",dict(source_sha256=policy_sha,
        function_sha256={f.__name__:old.sha(inspect.getsource(f).encode()) for f in (consensus_profile,apply_consensus_verdict)},
        paid_requests_in_replay=0,archived_real_requests=9,archived_synthetic_controls=3,
        unchanged_prompts=12,unchanged_images=36,unchanged_responses=12,navigation_interface_checks=check["passed"],
        rows=rows,scope="Deterministic rescoring of prior logged model responses. Four views show the same target door. Additional real controls include two wall selections, an out-of-set door and one color-instruction change. The three lighting interventions are synthetic. These known examples can diagnose the rule; they do not estimate accuracy on unseen scenes."))
    print(json.dumps(rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--policy-sha",default="")
    args=parser.parse_args()
    run(args.check,args.policy_sha)
