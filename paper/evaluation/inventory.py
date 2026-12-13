"""Validate the frozen panel, quarantine ambiguous runs and plan missing work offline."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

PANEL = "48f0f21020b3038121efd48e4f6dc880e47d3d1420c3a54745b3b55301d5cd3d"
LOCK = "987088778722085c9b9836df741e090783798a61a2d586cdfae58c60d11e0dc4"
BUNDLE = "eea3e4f09537fc410e8169495d3d011b707656fca10be913af61c91a47f091f3"
METADATA = "775570aa9e8ec233c76c815c1fb50b15f270169c78f5ae59b3b05d27239c2bb5"
MODEL = "gpt-6.2-sol"
CAMPAIGN = "native_20261115"
# Only terminal score files from the previously audited development ledger.
# These receipts are never read by the navigation policy.
DEVELOPMENT = {
    1: "dc8c5ae686e324ef1f61a61b8b6241884cfdd7b2adaa4a29c3c409dc91fa2c57",
    14: "279a9d5c485950d00d8d915bb5d955ee0e65d194a9fcfe78e23098d46423dcfb",
    21: "1f280bed1a1d9229ea73a394d05b229c531dd09dc9fb4014009730bab8302fdc",
    32: "91d06d86bce9d2b044a1d599b6702dcacc41ec8d3ae7f2d46c58c3045275eeae",
    39: "172af3a57624054ebec981859acd7e45545820b7cd19dbd84c0bcf487ede8f53",
    58: "6e54fdb7ae9a17b0b7bf77d376556b635691dcee356630b5731f48926a8fd09a",
    91: "0446ba9f6711a47e0a89704744f994dc275dca286150a3aa3c2e19f9a9328d93",
}


def require(condition, label):
    if not condition:
        raise ValueError(label)


def read(p):
    return json.loads(p.read_bytes())


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def digest(p):
    return sha(p.read_bytes())


def encoded(data):
    return (json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()


def publish(path, raw):
    """Never overwrite a snapshot, including during a concurrent invocation."""
    try:
        with path.open("xb") as f:
            f.write(raw)
    except FileExistsError:
        require(not path.is_symlink() and path.read_bytes() == raw, "snapshot conflict")


def sha_list(hashes):
    return "".join(h + "  " + k + "\n" for k, h in sorted(hashes.items())).encode()


def verify_files(folder, hashes):
    require(hashes and folder.resolve() == folder, "missing or redirected source")
    for name, value in hashes.items():
        p = folder / name
        require(p.resolve() == p and p.is_relative_to(folder) and digest(p) == value,
                f"source digest mismatch for {name}")


def frozen(root):
    cp = root / "mapping_runtime/batch/campaigns" / CAMPAIGN
    panel = root / "frontier_scenes/acceptance/most_many_category_attribute_frozen.jsonl"
    require(digest(cp / "lock.json") == LOCK and digest(panel) == PANEL, "panel or lock drift")
    lock = read(cp / "lock.json")
    items = list(map(json.loads, panel.read_bytes().splitlines()))
    require(lock["panel_sha256"] == PANEL and lock["episodes"] == items and
            len(items) == len({r["episode_id"] for r in items}) == 300 and
            Counter(r["condition"] for r in items) == {"many_category": 150, "many_attribute": 150},
            "panel membership or order")
    require(lock["model"] == "gpt-4o-2024-11-20" and lock["protocol"]["budget"] == 300,
            "native model or budget")
    release = root / ("sol_geometry_support_" + BUNDLE[:12])
    require(digest(release / "release_live.json") == METADATA, "release manifest changed")
    meta = read(release / "release_live.json")
    require(meta["policy_bundle"] == digest(release / "policy.sha256") == BUNDLE and
            sha_list(meta["sha256"]) == (release / "policy.sha256").read_bytes() and
            meta["model"] == MODEL and meta["provider"] == "apiyi" and meta["surface_evidence"] and
            meta["policy_start"] == meta["archived_requests"] == 0 and len(meta["sha256"]) == 165,
            "release identity")
    verify_files(release, meta["sha256"])
    return cp, lock, release, meta


def score(ep, row):
    """Check terminal status and the official count identities, not the success threshold alone."""
    require(ep["episode_id"] == row["episode_id"] and ep["target_mode"] == "many" and
            ep["required_target_count"] == row["quota"] and ep["max_steps_budget"] == 300 and
            ep["action_protocol"] == "goat", "wrong episode, quota or protocol")
    require(not ep["timed_out"] and ep["failure_reason"] in
            (None, "incomplete_finish", "max_steps", "wrong_stop") and
            ep["paper"]["status"] == "ok", "non-model termination")
    actions = [r["action"] for r in ep["paper"]["steps"]]
    n = len(actions)
    require(0 < n == ep["steps_taken"] <= 300 and
            [s["step"] for s in ep["paper"]["steps"]] == list(range(n)) and
            all(type(i) is int and 0 <= i <= 6 for i in actions) and
            actions.count(0) == int(ep["finished_by_agent"]) == int(actions[-1] == 0) and
            (n == 300 or actions[-1] == 0 or ep["success"]), "incomplete actions")
    require([r["step"] for r in ep["report_events"]] ==
            [i for i, action in enumerate(actions) if action == 6], "report timeline")
    found, errors, repeats = set(), 0, 0
    for event in ep["report_events"]:
        near, new, allowed, extra = (set(map(int, event[k])) for k in (
            "near_targets", "new_targets", "within_quota_targets", "over_quota_targets"))
        require(new == near - found and near == new | allowed | extra and
                len(near) == len(new) + len(allowed) + len(extra), "incoherent report sets")
        found.update(new)
        errors += int(not near) + len(extra)
        repeats += len(extra)
    require(len(found) == ep["found_count"] and found <= set(map(int, ep["approached_target_ids"])) and
            min(row["quota"], len(found)) == ep["true_positive_count"] and
            errors == ep["false_positive_count"] and repeats == ep["repeat_report_count"] and
            bool(ep["success"]) == (len(found) >= row["quota"]), "score mismatch")
    return {k: ep[k] for k in ("steps_taken", "true_positive_count", "false_positive_count",
                               "repeat_report_count", "success")}


def native(root, cp, row, agent):
    eid = row["episode_id"]
    receipt = cp / "accepted/native" / (eid + ".json")
    verified = root / "mapping_runtime/analysis/visibility" / CAMPAIGN / "verified" / receipt.name
    if not receipt.is_file():
        attempted = (cp / "attempts/native" / eid).exists() or verified.exists() or receipt.is_symlink()
        return {"status": "hold_attempt" if attempted else "missing"}
    marker = read(receipt)
    rt = root / "mapping_runtime"
    path = rt / "runs" / marker["run_id"] / "result.json"
    require(marker["lock"] == LOCK and marker["episode_id"] == eid and marker["arm"] == "native"
            and marker["namespace"] == "formal_frozen" and marker["evidence"]["server_run"] and
            path.resolve() == path and path.is_relative_to(rt / "runs") and
            str(path) == marker["result"] and digest(path) == marker["result_sha256"], "bad native seal")
    result = read(path)
    manifest = result["manifest"]
    cfg = manifest["arguments"]
    require(not result["journal_errors"] and len(result["episodes"]) == 1 and
            manifest["configuration_overrides"]["NAV_RUN_ID"] == marker["run_id"] and
            cfg["agent"] == agent and cfg["episode_id"] == eid and cfg["seed"] == 0 and
            cfg["threshold"] == .25 and cfg["goal_type"] == "description" and
            cfg["action_protocol"] == "goat" and cfg["instruction_policy"] == "first" and
            Path(cfg["dataset_dir"]).resolve() == (rt / "frozen_manyon").resolve(), "bad native protocol")
    metrics = score(result["episodes"][0], row)
    out = dict(status="skip_accepted", result_sha256=digest(path), receipt_sha256=digest(receipt),
               metrics=metrics)
    if verified.exists():
        vis = read(verified)
        require(vis["episode_id"] == eid and vis["source_result_sha256"] == out["result_sha256"] and
                vis["steps_replayed"] == metrics["steps_taken"], "unmatched visibility verification")
        out["visibility_sha256"] = digest(verified)
    else:
        out["status"] = "hold_visibility"
    return out


def review_trial(root, trial, row, ordinal, expected):
    result = trial / "official_episode_private.json"
    require(digest(result) == expected, "recorded score changed")
    ep = read(result)
    metrics = score(ep, row)
    end = read(trial / "finished.json")
    actions = read(trial / "executed_actions_private.json")
    feedback = read(trial / "actual_feedback_private.json")
    require(end["official_natural_end"] and end.get("actions", end.get("total_actions")) == len(actions)
            and actions == [s["action"] for s in ep["paper"]["steps"]], "unfinished trial")
    stage = trial.parent
    if (stage / "release_live.json").exists():
        snapshot = read(stage / "release_live.json")
        hashes = snapshot["sha256"]
        verify_files(stage, hashes)
        protocol = read(trial / "protocol_private.json")
        start = read(trial / "start_private.json")
        require(protocol["episode_hash"] == sha(row["episode_id"].encode()) and
                protocol["quota"] == row["quota"] and protocol["provider"] == "apiyi" and
                protocol["case"] == start["case"] == ordinal and protocol["action_budget"] == 300
                and protocol["model"] == MODEL and start["native_start"] and
                start["empty_map_and_memory"] and start["sol_bound_to_decision"], "protocol mismatch")
        cut = snapshot["policy_start"]
        offset = 0
    else:
        # The earliest integration used an external source folder and a physics replay.
        snapshot = read(stage / "release.json")
        hashes = snapshot["files"]
        verify_files(root / snapshot["stage"], hashes)
        live = read(trial / "live_enabled.json")
        replay = read(trial / "independent_physics_private.json")
        cut = offset = live["cut"]
        require(live["model"] == MODEL and live["confirmed_scene_and_map"] and
                replay["actions"] == len(actions) and replay["checked_feedback"] == len(feedback) and
                len(replay["positions_and_frames"]) == len(actions) + 1 and
                replay["official"]["success"] == metrics["success"], "legacy physics receipt")
    require(len(feedback) + offset in (len(actions), len(actions) - 1) and
            all(r["action_number"] == i and r["action"] == actions[i-1] and len(r["post_rgb"]) == 64
                for i, r in enumerate(feedback, 1 + offset)), "feedback sequence")
    return dict(status="skip_development", result_sha256=expected, policy_sha256=sha(sha_list(hashes)),
                activation_after=cut, metrics=metrics, route=str(trial.relative_to(root)))


def directory(root, ordinal):
    return root / f"paper_sol_{ordinal:03}_{BUNDLE[:12]}"


def audit_receipt(root, n):
    return root / f"paper_20261213/evaluation/private/verified/{BUNDLE}/{n:03}.json"


def check_system(root, n, row, original):
    marker = read(audit_receipt(root, n))
    stage = directory(root, n)
    trial = stage / f"trial{n}"
    require(stage.resolve() == stage and trial.resolve() == trial and marker["ordinal"] == n and
            marker["bundle"] == BUNDLE and marker["panel"] == PANEL and marker["lock"] == LOCK and
            marker["native"] == original["result_sha256"] and original["status"] == "skip_accepted",
            "unmatched system receipt")
    verify_files(stage, marker["evidence"])
    record = review_trial(root, trial, row, n, marker["result_sha256"])
    require(record["activation_after"] == 0 and
            marker["replayed"] == record["metrics"]["steps_taken"] and
            marker["policy_sha256"] == record["policy_sha256"], "incomplete replay")
    record["status"] = "skip_verified"
    return record


def plan(root):
    cp, lock, release, meta = frozen(root)
    known = {r["episode_id"] for r in lock["episodes"]}
    attempted = set()
    for f in (cp / "deferred_queue/deferred").glob("*.json"):
        attempted.add(read(f)["episode"])
    # An unaccepted result, or a result from an earlier pilot, is never permission to rerun it.
    other = set()
    for f in (root / "mapping_runtime/runs").glob("*/result.json"):
        result = read(f)
        ids = {e["episode_id"] for e in result.get("episodes", [])} & known
        if result.get("manifest", {}).get("arguments", {}).get("agent") == lock["native_agent"]:
            attempted |= ids
        else:
            other |= ids
    archived = {}
    for f in root.glob("*/trial*/protocol_private.json"):
        # Incomplete attempts remain unscored. Reserve their episode for manual recovery.
        p = read(f)
        pos = p.get("case")
        if isinstance(pos, int) and 1 <= pos <= len(lock["episodes"]):
            item = lock["episodes"][pos-1]
            if p.get("episode_hash") == sha(item["episode_id"].encode()):
                other.add(item["episode_id"])
    for f in root.glob("*/trial*/official_episode_private.json"):
        eid = read(f)["episode_id"]
        if eid in known:
            archived.setdefault(eid, {})[digest(f)] = f.parent
    entries = []
    for n, row in enumerate(lock["episodes"], 1):
        eid = row["episode_id"]
        original = native(root, cp, row, lock["native_agent"])
        if original["status"] == "missing" and eid in attempted:
            original["status"] = "hold_attempt"
        stage = directory(root, n)
        records = archived.get(eid, {})
        if n in DEVELOPMENT:
            expected = DEVELOPMENT[n]
            require(expected in records, f"archived evidence missing at {n}")
            system = review_trial(root, records[expected], row, n, expected)
        elif audit_receipt(root, n).exists():
            system = check_system(root, n, row, original)
        elif stage.exists() or stage.is_symlink():
            system = {"status": "hold_existing"}
        elif records or eid in other:
            system = {"status": "hold_review"}
        elif original["status"] == "skip_accepted":
            system = {"status": "ready"}
        else:
            system = {"status": "await_native"}
        entries.append(dict(ordinal=n, episode_id=eid, condition=row["condition"], quota=row["quota"],
                            native=original, system=system))
    summary = {"count": len(entries), "panel": PANEL, "lock": LOCK, "release": BUNDLE,
               "native_paused": (cp / "PAUSE").exists(),
               "native_launcher_matches": all(digest(Path(f)) == h for f, h in lock["files"].items()
                                               if Path(f).name == "start_mapping.py")}
    for arm in ("native", "system"):
        summary[arm] = dict(Counter(x[arm]["status"] for x in entries))
    summary["counts_by_condition"] = {c: dict(Counter(x["system"]["status"] for x in entries
                                                   if x["condition"] == c))
                                      for c in ("many_attribute", "many_category")}
    summary["inventory_sha256"] = sha(b"".join(map(encoded, entries)))
    return summary, entries, release, meta


def save(root, summary, rows):
    folder = root / "paper_20261213/evaluation/private" / sha(encoded(summary))
    require(folder.resolve() == folder, "snapshot directory redirected")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    publish(folder / "inventory.jsonl", b"".join(map(encoded, rows)))
    for name, arm, status in [("next_system", "system", "ready"), ("next_native", "native", "missing"),
                              ("deferred_native", "native", "hold_attempt")]:
        publish(folder / (name + ".txt"), "".join(
            str(r["ordinal"]) + "\n" for r in rows if r[arm]["status"] == status).encode())
    publish(folder / "summary.json", encoded(summary))
    return folder


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--save", action="store_true", help="write a private immutable plan")
    args = parser.parse_args()
    base = args.root.resolve(strict=True)
    report, records, _, _ = plan(base)
    if args.save:
        print("snapshot", save(base, report, records).name)
    print(json.dumps(report, indent=2))
