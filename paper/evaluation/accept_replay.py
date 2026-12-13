"""Audit a newly completed fresh run in a separate simulator with no inference calls."""
import argparse
import json
import os
from pathlib import Path
import sys

from inventory import (BUNDLE, LOCK, MODEL, PANEL, audit_receipt, digest, directory, encoded,
                       plan, publish, read, require, review_trial, sha, verify_files)
from prepare import check_dependencies, config, derive

REPLAY = "24c38f88b6605b6349a7e3b70ca055ddc32496144c5351e552cdf8abcbfd92cd"


def independent(root, stage, ordinal, trial):
    """Run the archived offline evaluator outside the decision process."""
    require(__debug__, "independent replay requires Python assertions")
    auditor = root / "sol_global_review_priority_20261212"
    require(digest(auditor / "accept_windows.py") == REPLAY, "independent replay source drift")
    sys.path[:0] = [str(stage), str(auditor), str(root / "registered_instance_audit_20261201"),
                    str(root / "door_color_revisit_20261202")]
    from frozen_source import frozen_case
    import sources
    import accept_windows
    sources.case = frozen_case
    ep = read(trial / "official_episode_private.json")
    acts = read(trial / "executed_actions_private.json")
    feedback = read(trial / "actual_feedback_private.json")
    require(len(feedback) == len(acts), "missing post-action evidence")
    result = accept_windows.independent_replay(ordinal, acts, feedback, ep)
    require(result["matched_official"] and result["matched_post_action_receipts"] == len(acts)
            and result["checked_reports"] == acts.count(6) and
            result["credited_distinct"] == ep["found_count"], "replay does not match terminal score")
    return len(acts)


def verify_responses(trial):
    """Check provider identity and payload bindings without exporting the content."""
    verified = []
    for directory_name in ("astra_upper_private", "astra_caption_private"):
        group = trial / directory_name
        paths = sorted(group.rglob("accepted.json"))
        require(paths, "no accepted responses in " + directory_name)
        for receipt in paths:
            p = receipt.parent
            require(p.resolve() == p and p.is_relative_to(trial), "redirected transport receipt")
            req, ack = read(p / "request.json"), read(receipt)
            require(ack["model"] == req["model"] == MODEL and
                    ack["provider"] == req["provider"] == "apiyi" and
                    ack["status"] == 200 and not ack["replayed"] and
                    ack["request_id"] == req["request_id"] and
                    ack["response_sha256"] == digest(p / "response.body") and
                    req["payload_sha256"] == digest(p / "request.body"), "transport mismatch")
            verified.append((digest(receipt), digest(p / "request.json")))
    return dict(responses=len(verified), response_manifest=sha(encoded(verified)))


def audit(root, n):
    _, records, release, meta = plan(root)
    require(1 <= n <= len(records), "ordinal outside the frozen panel")
    row = records[n - 1]
    require(row["system"]["status"] == "hold_existing", "expected one unverified fresh run")
    stage = directory(root, n)
    trial = stage / f"trial{n}"
    require(stage.resolve() == stage and trial.resolve() == trial and
            not list(stage.glob("transport_case_*")) and not (trial / "checkpoint.json").exists(),
            "redirected stage or restored history")
    check_dependencies(root)
    reference = config(root, records[31])
    source = {k: (release / k).read_bytes() for k in meta["sha256"]}
    _, manifest, info = derive(root, row, reference, source, meta, validation=True)
    require((stage / "policy.sha256").read_bytes() == manifest and
            read(stage / "release_live.json") == info, "wrong derived policy")
    verify_files(stage, info["sha256"])
    result_hash = digest(trial / "official_episode_private.json")
    checked = review_trial(root, trial, row, n, result_hash)
    live = read(trial / "start_live.json")
    activated = read(trial / "activated.json")
    require(live["archived_actions"] == activated["cut"] == 0 and
            activated["installed"] and live["first_action"] == 1 and live["model"] == MODEL and
            checked["activation_after"] == 0 and checked["policy_sha256"] == info["policy_bundle"],
            "non-fresh or incorrect activation")
    require({k + ".json": h for k, h in info["dataset_sha256"].items()}
            == read(trial / "protocol_private.json")["dataset_hashes"], "wrong dataset files")
    files = [stage / "policy.sha256", stage / "release_live.json"] + [
        trial / (name + ".json") for name in ("start_private", "protocol_private", "activated",
        "start_live", "executed_actions_private", "actual_feedback_private", "official_episode_private",
        "decision_evidence_private", "finished")]
    evidence = {str(f.relative_to(stage)): digest(f) for f in files}
    transport = verify_responses(trial)
    actions = independent(root, stage, n, trial)
    verify_files(stage, evidence)
    marker = dict(ordinal=n, panel=PANEL, lock=LOCK, bundle=BUNDLE, replay_source=REPLAY,
                  policy_sha256=info["policy_bundle"], native=row["native"]["result_sha256"],
                  result_sha256=result_hash, evidence=evidence, replayed=actions, **transport)
    dest = audit_receipt(root, n)
    require(dest.resolve() == dest, "redirected audit directory")
    dest.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    publish(dest, encoded(marker))
    return checked["metrics"]


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--ordinal", required=True, type=int)
    args = p.parse_args()
    print(json.dumps(audit(args.root.resolve(strict=True), args.ordinal), indent=2))
