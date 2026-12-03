"""Count advisory/native disagreements and check whether advisory reviews touched the ledger."""
from collections import Counter
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def audit():
    receipt, = (HERE / "trials").glob("*/*/accepted.json")
    evidence = read(receipt.with_name("decision_evidence_private.json"))
    folder = HERE.parent / "mapping_runtime" / "runs" / read(receipt)["run_id"] / "agent"
    events = [json.loads(line) for line in (folder / "native_route_private.jsonl").read_bytes().splitlines()]
    by_source = {}
    advice = Counter()
    for row in events:
        if row["event"] == "cue_evidence":
            assert row["advisory"] and not row["receipt"]
            advice[row["verdict"]] += 1
            by_source[row["cid"]] = (row["step"], row["verdict"])
    created = {r["candidate_id"] for r in evidence["observations"] if r["oid"] > 6}
    pairs = Counter()
    accepts_after_adverse = set()
    for d in evidence["decisions"]:
        for tool in d["tools"]:
            req = tool["request"]
            if req.get("name") != "commit_candidates":
                continue
            for r in req.get("reviews", []):
                cid = r.get("candidate_id")
                if cid not in by_source or by_source[cid][0] > d["step"]:
                    continue
                prior = by_source[cid][1]
                decision = str(r.get("verdict", "")).upper()
                pairs[prior + "_then_" + decision] += 1
                if prior in ("REJECT", "UNCERTAIN") and decision == "ACCEPT":
                    accepts_after_adverse.add(cid)
    return {"advisory_verdicts": dict(advice), "native_decisions_with_prior_advice": dict(pairs),
            "distinct_native_accepts_after_adverse_advice": len(accepts_after_adverse),
            "such_candidates_in_new_observations": len(accepts_after_adverse & created)}


if __name__ == "__main__":
    out = audit()
    (HERE / "review_authority.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out))
