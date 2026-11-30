"""Intercept the native HTTP payload at archived arrivals. The transport never opens a socket."""
import base64
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / name) for name in (
    "claim_control_20261130e", "report_reverify_20261130c", "claim_control_vision_20261130e",
    "private_sources/MOST-Nav",
)]
from controlled_agent import SharedClaimAgent, REVIEW_MESSAGE
from consensus import ConsensusVision
from replay_visual import cases, Frames, RT, read
from agents.nav_agent import NavAgent
from decision.agent_loop import DecisionLoop
from decision.vlm import VLMDecisionClient


class Captured(BaseException):
    pass


def fingerprint(text):
    return hashlib.sha256(text.encode()).hexdigest()


def archived_event(ref, step):
    r = read(ref)
    location = Path(r["result"])
    assert hashlib.sha256(location.read_bytes()).hexdigest() == r["result_sha256"]
    ep, = read(location)["episodes"]
    claim, = [c for c in ep["paper"]["agent_trace"]["final_memory"]["report_claims"] if c["step"] == step]
    with (location.parent / "agent/vlm_calls.jsonl").open() as log:
        history = [q for q in map(json.loads, log) if q["kind"] == "decision" and
                   str(q["context"].get("step")) == str(step) and q["context"].get("event") == "arrival"]
    if len(history) != 1 or (history[0].get("parsed_output") or {}).get("action") != "REPORT_FOUND":
        return None
    q, = history
    assert q["model"] == "gpt-4o-2024-11-20"
    images = {}
    for image in q["images"]:
        data = Path(image["saved_path"]).read_bytes()
        assert len(data) == image["bytes"] and hashlib.sha1(data).hexdigest() == image["sha1"]
        images[image["label"]] = data
    assert len(images) == len(q["images"])
    start = q["prompt"].index("World state:\n") + len("World state:\n")
    state, _ = json.JSONDecoder().raw_decode(q["prompt"][start:])
    node = SimpleNamespace(iid=claim["instance_id"], observation_ids=claim["observation_ids"], reported=False)
    assert state["arrival"]["target_instance_id"] == node.iid
    records = {o["observation_id"]: SimpleNamespace(**o) for o in ep["paper"]["agent_trace"]["observations"]
               if o["step"] <= step}
    assert all(k in records for k in node.observation_ids)
    eid = ep["episode_id"]
    agent = object.__new__(SharedClaimAgent)
    agent.target_instance_id = node.iid
    agent.instance_store = SimpleNamespace(get=lambda i: node if i == node.iid else None, observations=records)
    agent.client = Frames(RT / "runs" / r["evidence"]["server_run"] / "mapping/diagnostics" / (eid + "_frames"))
    agent.output_dir = None
    agent._goal_images_payload = lambda: []
    agent._claim_hint_cache = {}
    agent._decision_window_entries = lambda: []
    agent._paper_trace_kwargs = lambda *args: {}
    current_file, = [i["saved_path"] for i in q["images"] if i["label"] == "current_observation"]
    with Image.open(current_file) as img:
        rgb = np.asarray(img.convert("RGB")).copy()
    return agent, SimpleNamespace(rgb=rgb, episode_id=eid, step_count=step, goal_text=ep["goal_text"]), state, images, q


def run_payload(agent, obs, state, images, history, variant):
    sent = []

    def intercept(url, *, headers, json, timeout):
        assert url == "http://invalid.invalid/v1/chat/completions"
        sent.append(json)
        raise Captured

    agent.vlm = VLMDecisionClient("http://invalid.invalid/v1", model=history["model"], post_fn=intercept)
    agent.decision_loop = DecisionLoop(agent.vlm.agentic_chat)
    agent._pending_decision_images = [(label, raw) for label, raw in images.items()
                                      if label not in ("current_observation", "topdown_map", "selected_candidate")]
    initial = [(label, images[label]) for label in ("current_observation", "selected_candidate") if label in images]
    hist = history["prompt"]
    # Retain the serialized original historical window. The native code still generates all state,
    # event, image labels and guidance from the actual objects for this call.
    win = "\nRecent decision window ("
    window = hist[hist.index(win):hist.index("\nEvent: arrival")] if win in hist else None
    decider = SharedClaimAgent._decider_next if variant else NavAgent._decider_next
    try:
        with patch("decision.prompts._render_decision_window", return_value=window):
            decider(agent, obs, "arrival", initial, lambda: (dict(state), images.get("topdown_map")))
    except Captured:
        pass
    assert len(sent) == 1
    payload, = sent
    content = payload["messages"][1]["content"]
    prompt = content[0]["text"]
    decoded = []
    for n in range(1, len(content), 2):
        label = content[n]["text"].split("Image label: ", 1)[1]
        artifact = base64.b64decode(content[n+1]["image_url"]["url"].split(",", 1)[1], validate=True)
        decoded.append((label, hashlib.sha1(artifact).hexdigest()))
    return payload, prompt, decoded


def check(ref, t, title, vision, *, require_hint=False, test_spare=False):
    saved = archived_event(ref, t)
    if saved is None:
        return None
    agent, obs, state, images, history = saved
    agent._control_vision = vision
    agent.vlm = VLMDecisionClient()
    hint, crop = agent._arrival_hint(obs, agent.instance_store.get(agent.target_instance_id))
    if require_hint and hint is None:
        return None
    original_payload, original, old_images = run_payload(agent, obs, state, images, history, False)
    assert original == history["prompt"], "original archived prompt did not reconstruct byte-for-byte"
    assert old_images == [(x["label"],x["sha1"]) for x in history["images"]]
    updated_payload, updated, new_images = run_payload(agent, obs, state, images, history, True)
    assert original_payload["messages"][0] == updated_payload["messages"][0]
    assert all(v == updated_payload[k] for k,v in original_payload.items() if k != "messages")
    text = json.dumps(state,ensure_ascii=False)
    assert original.count(text) == 1
    if hint:
        assert hint == {"iid":agent.target_instance_id,"source":"registered crop and current RGB","message":REVIEW_MESSAGE}
        assert crop and updated == original.replace(text, json.dumps(dict(state, visual_claim_review=hint),ensure_ascii=False),1)
    else:
        assert updated == original
    preserved = [x for x in new_images if x[0] != "registered_candidate_crop"]
    assert preserved == old_images
    if hint and (len(images)<4 or test_spare):
        if len(images)<4:
            assert ("registered_candidate_crop",hashlib.sha1(crop).hexdigest()) in new_images
    if hint and len(images)==4:
        assert new_images == old_images
    out=dict(case=title,step=t,archived_action="REPORT_FOUND",decision_source="historical",
             original_images=len(old_images),candidate_images=len(new_images),
             original_prompt_byte_identical=True,original_image_bytes_and_order_preserved=True,
             same_system_and_generation_settings=True,warning=bool(hint),
             registered_crop_sent=any(k=="registered_candidate_crop" for k,_ in new_images))
    if test_spare and hint and len(images)==4:
        spare={k:v for k,v in images.items() if k in ("current_observation","topdown_map","selected_candidate")}
        _,_,base=run_payload(agent,obs,state,spare,history,False)
        _,_,extra=run_payload(agent,obs,state,spare,history,True)
        assert [k for k in extra if k[0]!="registered_candidate_crop"]==base
        assert ("registered_candidate_crop",hashlib.sha1(crop).hexdigest()) in extra
        out["three_image_contract_modified_input"]=True
    return out


def main():
    assert int(os.getenv("NAV_VLM_MAX_IMAGES","4"))==4
    vision=ConsensusVision()
    result=[]
    try:
        dev=cases("dev")
        result.extend(check(ref,t,key,vision,test_spare=(t==82)) for ref,seq in zip(dev,(
              ((103,"clock"),(139,"clock")),((82,"mirror"),))) for t,key in seq)
        assert [row["warning"] for row in result]==[False,False,True]
        prior=read(ROOT/"claim_control_vision_20261130e"/"private_heldout.json")
        refs={read(p)["run_id"]:p for p in cases("heldout")}
        checked=0
        for example in sorted(prior,key=lambda c:(c["eid"],c["run"])):
            for row in sorted(example["rows"],key=lambda r:r["step"]):
                if row["decision"]!="reobserve" or not row["new"]:continue
                checked+=1
                v=check(refs[example["run"]],row["step"],f"historically_correct_{len(result)-2}",vision,require_hint=True)
                if v is not None:
                    result.append(v)
                    if len(result)==5:break
            if len(result)==5:break
        assert len(result)==5
    finally:
        vision.close()
    out=dict(offline=True,external_requests=0,modified_policy_decisions_sampled=0,
             eligible_historical_correct_preliminary_events_inspected=checked,events=result,
             combined_agent_sha256=hashlib.sha256((ROOT/"claim_control_20261130e/controlled_agent.py").read_bytes()).hexdigest())
    (HERE/"payload_acceptance.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out),flush=True)


if __name__ == "__main__":
    main()
