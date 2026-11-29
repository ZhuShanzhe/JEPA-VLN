"""Count independent locations where changing only the terminal yaw flips the visibility label."""
from collections import Counter, defaultdict
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def read(path):
    return json.loads(path.read_text())


def main():
    cohorts = read(ROOT/"new_view_20261129/view_design.json")["cohorts"]
    held_out = set(cohorts["blind"]) | set(read(ROOT/"layout_audit_20261129/fresh_design.json")["houses"])
    assert len(held_out) == 6
    assert len(set(cohorts["train"]) | set(cohorts["val"]) | held_out) == 24
    result = {}
    for split in ("train", "val"):
        counts = Counter()
        for house in cohorts[split]:
            examples = read(ROOT/"joint_train_20261129/private_branches"/(split+"_"+house)/"done.json")
            groups = defaultdict(list)
            for row in examples:
                groups[row["group"]].append(row)
            for rows in groups.values():
                # A shared action prefix through the last forward guarantees an identical camera
                # location under the deterministic transition, independent of terminal turns.
                by_prefix = defaultdict(list)
                for row in rows:
                    plan = row["plan"]
                    end = max((i+1 for i,a in enumerate(plan) if a==1), default=0)
                    by_prefix[tuple(plan[:end])].append(row)
                event_has_contrast = False
                for prefix, variants in by_prefix.items():
                    if len(variants)<2:
                        continue
                    assert len({r["reached"] for r in variants}) == 1
                    headings = {(r["plan"].count(2)-r["plan"].count(3))%12 for r in variants}
                    assert len(headings) == len(variants)
                    if not variants[0]["reached"]:
                        continue
                    labels = {r["pixels"]>=369 for r in variants}
                    kind = "translated" if prefix else "turn_only"
                    counts[kind+"_positions"] += 1
                    if len(labels)==2:
                        counts[kind+"_position_with_yaw_contrast"] += 1
                        event_has_contrast = True
                counts["obstruction_events"] += 1
                counts["events_with_yaw_contrast"] += event_has_contrast
            counts["branches"] += len(examples)
        result[split] = counts
    (HERE/"training_contrast.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
