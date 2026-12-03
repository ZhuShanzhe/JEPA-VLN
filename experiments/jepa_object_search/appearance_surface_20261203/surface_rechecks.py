"""Recheck fixed original candidate surfaces using the navigation agent's request and decision."""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path

from surface_samples import HERE, ROOT, frozen_samples, old
from surface_agent import apply_surface_verdict, build_surface_review, VLMDecisionClient


def prepare():
    samples, proof = frozen_samples()
    previous = old.read(HERE / "surface_private/pregistered_input_hashes.json")
    assert previous == proof
    rows = []
    for kind, mid, action, rgb, goal, proposal, episode, panel, mask in samples:
        prompt, images, _, measurement = build_surface_review(
            rgb, proposal["bbox"], goal, proposal["candidate_id"], proposal.get("goal_index"), panel, mask)
        assert measurement["mask_valid"] and measurement["n_selected"] == int(mask.sum())
        assert images[0][1] == rgb and [name for name, data in images] == [
            "source_frame", "unmarked_crop", "selected_left_complement_right"]
        assert len(VLMDecisionClient._image_parts(images)) == len(images)
        rows.append((kind, mid, action, goal, proposal, episode, prompt, images, measurement))
    assert len(rows) == 9
    return rows


def main(check_only):
    os.umask(0o077)
    prepared = prepare()
    policy = old.sha((HERE / "surface_agent.py").read_bytes())
    mapper = old.sha((HERE / "surface_mapper.py").read_bytes())
    if check_only:
        print(json.dumps({"ready": len(prepared), "surface_agent": policy, "mapper": mapper}))
        return
    assert policy == os.environ["FROZEN_SURFACE_SHA"] and mapper == os.environ["FROZEN_MAPPER_SHA"]
    box = HERE / "surface_private"
    previous = old.read(ROOT / "appearance_tolerance_20261203/registered_rechecks_public.json")
    prior = {(r["case"], r["source_action"], r["mask_id"]): r["effective"] for r in previous["rows"]}
    client = VLMDecisionClient.from_env()
    assert client.enabled and client.model == old.MODEL
    client.set_trace_path(str(box / "calls.jsonl"))
    client.image_dir = str(box / "images")
    (box / "images").mkdir(exist_ok=True)
    assert not (box / "calls.jsonl").exists() or not old.lines(box / "calls.jsonl")
    start = old.GATEWAY.stat().st_size
    with (box / "started.json").open("x") as stream:
        json.dump(dict(source=policy, mapper=mapper, gateway_offset=start, requests=[
            dict(case=k, mask_id=m, source_action=a, prompt_sha=old.sha(t.encode()),
                 image_sha=[old.sha(b) for _, b in imgs]) for k, m, a, g, p, e, t, imgs, s in prepared]), stream)
    rows = []
    for seq, (kind, mid, action, goal, proposal, episode, prompt, images, measure) in enumerate(prepared):
        client.set_trace_context(episode=episode, source_step=action-1, source_frame=proposal["frame_id"],
                                 step=action-1, event="native_cue_appearance", goal_text=goal)
        answer = client.chat_json(prompt, images=images, trace_kind="native_cue_appearance")
        call, = old.lines(box / "calls.jsonl")[seq:]
        assert call["ok"] and isinstance(answer, dict) and call["kind"] == "native_cue_appearance"
        assert [(i["label"], i["sha1"]) for i in call["images"]] == [
            (name, hashlib.sha1(data).hexdigest()) for name, data in images]
        effective = apply_surface_verdict(answer, measure)["verdict"]
        assert effective in ("ACCEPT", "REJECT", "UNCERTAIN")
        summary = {k: answer.get(k) for k in (
            "object_type", "category_evidence", "ownership", "color_relation", "requested_family", "surface_finish")}
        rows.append(dict(case=kind, source_action=action, mask_id=mid, prior=prior.get((kind, action, mid)),
                         effective=effective, raw_model_verdict=answer.get("verdict"),
                         light_surface_bin=measure["light_surface_bin"], measured_pixels=measure["n_selected"],
                         lab_median=measure["raw_Lab_median"], **summary))
        old.write(box / "progress.json", rows)
        print(kind, action, mid, effective, flush=True)
    with old.GATEWAY.open("rb") as stream:
        stream.seek(start)
        ledger = [json.loads(l) for l in stream if l.strip()]
    success = [r for r in ledger if r.get("event") == "success"]
    assert len(success) == 9 and all(
        r.get("status") == 200 and r.get("provider") == "apiyi" and
        r.get("reported_model") == r.get("model") == old.MODEL for r in success)
    assert not any(r.get("event") == "outcome_unknown" for r in ledger)
    old.write(HERE / "surface_rechecks_public.json", dict(verified_calls=len(success), provider="apiyi",
        model=old.MODEL, source_sha256=policy, mapper_sha256=mapper, shared_functions={
            f.__name__: old.sha(inspect.getsource(f).encode()) for f in (build_surface_review, apply_surface_verdict)},
        rows=rows, scope="Single draws on exact previously archived native SAM surfaces. Four views of one target, one other task target, two natural wall selections, one other door outside the task targets, and one counterfactual changed-color instruction. Offline semantic labels do not identify the true reflectance of real surfaces. No navigation or official report was produced."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    main(parser.parse_args().check)
