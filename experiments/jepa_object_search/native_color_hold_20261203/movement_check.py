"""Check executed observation actions against the official replay and the unpaid pixel audit."""
import hashlib
import json
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def audit():
    receipt, = (HERE / "trials").glob("*/*/accepted.json")
    assert hashlib.sha256(receipt.with_name("branch.json").read_bytes()).hexdigest() == read(receipt)["result_sha"]
    actual = read(receipt.with_name("executed_actions_private.json"))
    agent_root = HERE.parent / "mapping_runtime" / "runs" / read(receipt)["run_id"] / "agent"
    events = [json.loads(x) for x in (agent_root / "native_route_private.jsonl").read_bytes().splitlines()]
    selected = {e["step"]: e for e in events if e["event"] == "route_chosen"}
    applied = {e["step"]: e for e in events if e["event"] == "action_applied"}
    official = read(HERE / "official_result.json")
    physical = {r["action_number"]-1: r for r in official["JEPA_executed_motion"]}
    assert set(physical) == set(applied)
    target = int(read(receipt.with_name("attribution_meta_private.json"))["target_ids"][4])
    counts = {"commands": len(applied), "measured_turns": 0, "measured_translations": 0,
              "no_measurable_motion": 0, "no_successor_pose_for_measurement": 0,
              "camera_pairs": 0, "fifth_target_larger_after_motion": 0,
              "fifth_target_first_visible": 0}
    unique_sources = set()
    with np.load(receipt.with_name("attribution_views_private.npz")) as data:
        action_numbers = data["semantic_actions"].tolist()
        frames = data["semantic"]
        for step, event in sorted(applied.items()):
            plan = selected[step]
            unique_sources.add(plan["cid"])
            act = event["action"]
            assert plan["actions"][0] == actual[step] == physical[step]["command"] == act
            motion = physical[step]
            if "displacement_m" not in motion:
                counts["no_successor_pose_for_measurement"] += 1
            elif act == 1 and motion["displacement_m"] > .001:
                counts["measured_translations"] += 1
            elif act in (2, 3) and motion["rotation_deg"] > .1:
                counts["measured_turns"] += 1
            else:
                counts["no_measurable_motion"] += 1
            if step+2 not in action_numbers:
                continue
            before = np.count_nonzero(frames[action_numbers.index(step+1)] == target)
            after = np.count_nonzero(frames[action_numbers.index(step+2)] == target)
            counts["camera_pairs"] += 1
            counts["fifth_target_larger_after_motion"] += int(after > before)
            counts["fifth_target_first_visible"] += int(after > 0 and before == 0)
    counts["distinct_source_candidates"] = len(unique_sources)
    return counts


if __name__ == "__main__":
    out = audit()
    print(json.dumps(out))
    (HERE/"observation_motion.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
