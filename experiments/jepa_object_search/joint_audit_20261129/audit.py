"""Check per-task prefix invariance and inspect which visibility and report opportunities changed."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT / "blocked_eval_20261129/private/frozen"


def read(path):
    return json.loads(path.read_text())


def audit(current):
    results = defaultdict(Counter)
    by_house = defaultdict(Counter)
    old = sorted(OLD.glob("*/*/*/score.json"))
    assert len(old) == 166
    assert {p.relative_to(OLD) for p in old} == {
        p.relative_to(current) for p in current.glob("*/*/*/score.json")
    }
    for src in old:
        rel = src.relative_to(OLD)
        a, b = read(src), read(current/rel)
        ta, tb = read(src.with_name("trace.json")), read((current/rel).with_name("trace.json"))
        trigger = a["low"].get("first_recovery_step")
        assert trigger == b["low"].get("first_recovery_step")
        stop = trigger + 1 if trigger is not None else None
        for k in ("actions", "bumps", "pitch_deg", "posthoc_clear_level"):
            assert ta[k][:stop] == tb[k][:stop], (rel, k)
        if trigger is None:
            assert a["outcome"] == b["outcome"]
        before, after = a["outcome"], b["outcome"]
        for key in ("all", rel.parts[0]):
            r = results[key]
            r[before + " -> " + after] += 1
            if trigger is None:
                continue
            old_frames = sum(ta["posthoc_clear_level"][stop:])
            new_frames = sum(tb["posthoc_clear_level"][stop:])
            group = "gained" if before != "correct" and after == "correct" else (
                "lost" if before == "correct" and after != "correct" else "other")
            if group in {"lost", "gained"}:
                r[f"{group}: previous visible {bool(old_frames)}, now visible {bool(new_frames)}"] += 1
                r[f"{group}: now {after}"] += 1
                for arm, trace in (("old", ta), ("new", tb)):
                    actions = trace["actions"][stop:]
                    r[f"{group}: {arm} turns"] += sum(a in (2,3) for a in actions)
                    r[f"{group}: {arm} forward attempts"] += actions.count(1)
                    r[f"{group}: {arm} visible level frames"] += sum(trace["posthoc_clear_level"][stop:])
        house = by_house[rel.parts[1]]
        house["cases"] += 1
        house["before"] += before == "correct"
        house["after"] += after == "correct"
    assert sum(n for k,n in results["all"].items() if k.startswith("correct -> ")) == 57
    return dict(transitions=results, by_house=list(by_house.values()),
                identical_prefix_cases=len(old))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("new_result_root", type=Path)
    args = parser.parse_args()
    (HERE/"audit.json").write_text(json.dumps(audit(args.new_result_root), indent=2)+"\n")
