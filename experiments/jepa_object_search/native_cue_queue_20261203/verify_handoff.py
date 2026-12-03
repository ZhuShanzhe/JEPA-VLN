"""Audit source-frame continuity from the supplemental selection through native registration."""
from collections import Counter
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    receipt, = (HERE / "trials" / "cue_queue").glob("*/accepted.json")
    agent = HERE.parent / "mapping_runtime" / "runs" / json.loads(receipt.read_bytes())["run_id"] / "agent"
    rows = [json.loads(line) for line in (agent / "native_route_private.jsonl").read_bytes().splitlines()]
    sources = {}
    queued = set()
    completed = set()
    selected = set()
    source_per_candidate = {}
    delayed = []
    reviews = Counter()
    for row in rows:
        name = row["event"]
        frame = row.get("frame_id")
        if name == "cue_review":
            original = (row["source_step"], row["rgb_sha256"])
            assert sources.setdefault(frame, original) == original
        elif name == "cue_selection":
            assert sources[frame][0] == row["source_step"]
            selected.update((frame, mid) for mid in row["selected_ids"])
        elif name == "cue_pick":
            pairs = {(frame, mid) for mid in row["selected_ids"]}
            assert pairs <= selected
            if row["queued"]:
                queued.update(pairs)
            for proposal in row["proposals"]:
                key = frame, proposal["mask_id"]
                assert key in pairs
                assert source_per_candidate.setdefault(proposal["candidate_id"], frame) == frame
                if key in queued and key not in completed:
                    delayed.append(row["step"] - sources[frame][0])
                completed.add(key)
        elif name == "cue_evidence":
            assert source_per_candidate[row["cid"]] == frame
            assert (row["source_step"], row["rgb_sha256"]) == sources[frame]
            reviews[row["verdict"]] += 1
    return dict(reviewed_frames=len(sources), distinct_frame_mask_selections=len(selected),
                ever_queued=len(queued), queued_then_registered_same_frame=len(queued & completed),
                queued_without_candidate_at_window_end=len(queued - completed),
                distinct_frame_masks_in_native_proposals=len(completed),
                delayed_registration_min_actions=min(delayed, default=None),
                delayed_registration_max_actions=max(delayed, default=None),
                evidence_verdicts_same_source=dict(reviews))


if __name__ == "__main__":
    out = main()
    (HERE / "handoff_checks.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out))
