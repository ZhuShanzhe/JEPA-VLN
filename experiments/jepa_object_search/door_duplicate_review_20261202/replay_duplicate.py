"""Use ground truth after the run to verify target identity and report scores."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / path) for path in (
    "door_jepa_closed_loop_20261202", "door_color_revisit_20261202",
)]
from audit_score_pairs import audit, case, evidence
from replay_color import rescore_reports
from summary_duplicate import TRIAL, decisions


if __name__ == "__main__":
    replies = [r.get("parsed_output") for r in decisions(TRIAL)]
    duplicates = {q.get("duplicate_of") for q in replies if isinstance(q, dict) and q.get("decision") == "DUPLICATE"}
    prior_instance = next(iter(duplicates)) if len(duplicates) == 1 else None
    verified_source = None
    if prior_instance is not None:
        prior = HERE.parent / "registered_instance_audit_20261201/private/fixed_jepa/32.json"
        receipt, _, _ = evidence("fixed_jepa", case(32))
        stored = json.loads(prior.read_bytes())
        assert stored["sha"] == receipt["result_sha256"]
        identities = {row["registered_unique_eligible"] for row in stored["rows"]
                      if row["step"] < 163 and row["iid"] == prior_instance and row["all_sources_verified"]
                      and row["registered_unique_eligible"] is not None}
        verified_source = next(iter(identities)) if len(identities) == 1 else None
    results = audit(TRIAL, include_credit_history=True, prior_instance=prior_instance,
                    prior_source_identity=verified_source)
    results["independently_rescored"] = rescore_reports(TRIAL)
    print(json.dumps(results, indent=2))
