"""Prepare an isolated Sol run. This command never imports the policy or calls a provider."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from inventory import (BUNDLE, CAMPAIGN, METADATA, MODEL, digest, directory, encoded,
                       plan, publish, read, require, sha, sha_list, verify_files)

FREEZE = "b3155fff69505eed204bcd92423bef54a6f0e1266281c4fac82ac3b6fb7c6576"
COMMON = ("max_steps", "threshold", "instruction_policy", "seed", "action_protocol",
          "max_steps_per_target", "episode_timeout_seconds", "pool_match_threshold",
          "goal_type", "config", "scene_root", "dataset_dir", "legacy_agent_api")
# Only path labels and the frozen ordinal may vary. Bind to the exact source release above.
LABEL_FILES = frozenset({"bounded_view.py", "check_integrated_rooms.py", "early_appearance.py",
                         "monitor_integrated.py", "persistent_revisit.py", "receipts69.py",
                         "replay_physical.py", "resume_documented_sol.py", "run_case.py",
                         "start.sh", "unselected_relook.py", "watch_same_snapshot.py"})


def check_dependencies(root):
    paper = root / "paper_20261213"
    require(digest(paper / "manifests/freeze.json") == FREEZE, "archive binding changed")
    subprocess.run([sys.executable, "-B", str(paper / "ops/verify_release.py")],
                   check=True, stdout=subprocess.PIPE)
    routing = read(root / "private_runtime/most_vlm/request_failover.json")
    require(sorted(routing["apiyi_routes"][MODEL]) == [1, 2, 3, 4] and
            routing["retry_after_error_seconds"] == 180, "provider policy changed")


def config(root, entry):
    rt = root / "mapping_runtime"
    cp = rt / "batch/campaigns" / CAMPAIGN
    ref = cp / "accepted/native" / (entry["episode_id"] + ".json")
    receipt = read(ref)
    p = Path(receipt["result"])
    require(digest(ref) == entry["native"]["receipt_sha256"] and
            digest(p) == entry["native"]["result_sha256"], "native source changed")
    return read(p)["manifest"]["arguments"]


def selected(entries, ordinal=None):
    if ordinal is None:
        return [r for r in entries if r["system"]["status"] == "ready"]
    require(1 <= ordinal <= len(entries), "ordinal outside the frozen panel")
    row = entries[ordinal - 1]
    require(row["ordinal"] == ordinal and row["system"]["status"] == "ready" and
            row["native"]["status"] == "skip_accepted", f"not eligible: {row['system']['status']}")
    return [row]


def render(source, ordinal):
    files = dict(source)
    for name in LABEL_FILES:
        raw = files[name]
        require(b"trial58" in raw, "unexpected template")
        raw = raw.replace(b"trial58", f"trial{ordinal}".encode())
        raw = raw.replace(b"case58_", f"case{ordinal}_".encode())
        if name == "run_case.py":
            require(raw.count(b"\nCASE = 58\n") == 1, "unknown case declaration")
            raw = raw.replace(b"\nCASE = 58\n", f"\nCASE = {ordinal}\n".encode())
        if name.endswith(".py"):
            compile(raw, name, "exec")
        files[name] = raw
    require(b"sources = local\n" in files["receipts69.py"] and
            b"empty_map_and_memory=True" in files["run_case.py"] and
            b"install_surface_evidence(agent)" in files["run_case.py"] and
            b"install_identity_guard(agent)" in files["run_case.py"], "invalid fresh-start template")
    subprocess.run(["bash", "-n"], input=files["start.sh"], check=True)
    return files


def derive(root, row, reference, source, meta, *, validation=False):
    n = row["ordinal"]
    accepted_states = {"hold_existing", "skip_verified"} if validation else {"ready"}
    require(row["system"]["status"] in accepted_states and row["native"]["status"] == "skip_accepted",
            "unverified or already complete")
    cfg = config(root, row)
    require(all(cfg[k] == reference[k] for k in COMMON), "baseline config differs")
    scene = row["episode_id"].split("_ep")[0]
    data = Path(cfg["dataset_dir"]) / scene
    hashes = {name: digest(data / (name + ".json")) for name in ("episodes", "queries", "goals")}
    files = render(source, n)
    new = {k: sha(v) for k, v in files.items()}
    require({k for k, h in new.items() if h != meta["sha256"][k]} == LABEL_FILES,
            "unexpected difference from immutable policy")
    manifest = sha_list(new)
    info = dict(meta, case=n, episode=row["episode_id"], quota=row["quota"],
                order=n, policy_start=0, archived_requests=0, mapper_port=20100+n,
                source="sol_geometry_support_" + BUNDLE[:12], source_hash=METADATA,
                source_bundle=BUNDLE, sha256=new, policy_bundle=sha(manifest),
                scheduler_sha256=new["run_case.py"], launcher_sha256=new["start.sh"],
                independent_development_check=False, preparation="fresh frozen episode",
                native_result_sha256=row["native"]["result_sha256"], archive_sha256=FREEZE,
                dataset_sha256=hashes)
    return files, manifest, info


def materialize(root, row, built):
    """Reserve a new sibling of the template. Interrupted preparations stay on hold."""
    require(row["system"]["status"] == "ready" and row["native"]["status"] == "skip_accepted",
            "refuse duplicate stage")
    stage = directory(root, row["ordinal"])
    files, manifest, info = built
    require(stage.resolve() == stage and stage.parent == root, "unsafe stage path")
    stage.mkdir(mode=0o700, exist_ok=False)
    for name, raw in files.items():
        dest = stage / name
        require(dest.resolve() == dest and dest.is_relative_to(stage), "unsafe filename")
        dest.parent.mkdir(parents=True, exist_ok=True)
        publish(dest, raw)
    verify_files(stage, info["sha256"])
    publish(stage / "policy.sha256", manifest)
    publish(stage / "release_live.json", encoded(info))
    require(not (stage / f"trial{row['ordinal']}").exists() and
            not list(stage.glob("transport_case_*")), "nonempty run folder")
    return stage


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--ordinal", type=int)
    p.add_argument("--stage", action="store_true", help="write one new run directory without starting it")
    args = p.parse_args()
    if args.stage and args.ordinal is None:
        p.error("staging requires exactly one --ordinal")
    root = args.root.resolve(strict=True)
    report, records, release, meta = plan(root)
    jobs = selected(records, args.ordinal)
    check_dependencies(root)
    # Match the same protocol reference as the unmodified launch wrapper.
    reference = config(root, records[31])
    source = {name: (release / name).read_bytes() for name in meta["sha256"]}
    require({k: sha(raw) for k, raw in source.items()} == meta["sha256"], "changed template")
    receipts = []
    for row in jobs:
        built = derive(root, row, reference, source, meta)
        info = built[2]
        receipts.append((row["ordinal"], info["policy_bundle"], info["dataset_sha256"]))
        if args.stage:
            stage = materialize(root, row, built)
            print("prepared", stage.name, "mapper port", info["mapper_port"])
    print(json.dumps(dict(mode="stage" if args.stage else "dry-run", started=0,
                          eligible_checked=len(receipts), inventory=report["inventory_sha256"],
                          release=BUNDLE, templates_sha256=sha(encoded(receipts))), indent=2))


if __name__ == "__main__":
    main()
