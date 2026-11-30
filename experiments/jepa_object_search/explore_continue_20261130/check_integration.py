"""Test the combined entry on archived per-report evidence decisions; never use score-side fields as inputs."""
import json
from pathlib import Path
from types import SimpleNamespace
from archived_evidence_continue_agent import ContinuedSearchAgent, NativeContinuedSearchAgent
from report_agent import ReportEvidenceMixin
from conservative_agent import StationQuotaMixin
from identity_evidence import ClaimLedger
from continue_agent import ContinueSearchMixin
HERE=Path(__file__).resolve().parent
runs=json.loads((HERE.parent/"report_evidence_20261130/private_joined.json").read_bytes())
records=[]
conflict_controls=0
for cls in (ContinuedSearchAgent,NativeContinuedSearchAgent):
    assert cls.continuation_quota is StationQuotaMixin.continuation_quota
    for run in runs:
        for row in run["rows"]:
            if row["reason"]!="source_crop_class_conflict":continue
            # Score-side labels are consulted only after the ledger's verdict to count the
            # historical true reports protected by this safeguard.
            a=object.__new__(cls)
            a._ledger=ClaimLedger();a._target_mode="many";a._reported_count=a._target_count=1
            a._ledger.add(row["claim"],row["station"],[],row["reason"])
            q=a.continuation_quota(None)
            assert q=={"confirmed":1,"pending":0} and a._should_finish(None)
            if cls is ContinuedSearchAgent and row["new"]:conflict_controls+=1
assert conflict_controls>0
for run in runs:
    if run["arm"]!="adapted_panel":continue
    a=object.__new__(ContinuedSearchAgent)
    a._ledger=ClaimLedger();a._target_count=int(run["quota"]);a._target_mode="many";a._reported_count=0;a._image_goal_mode=False
    assert type(a)._report_found is ReportEvidenceMixin._report_found
    assert type(a)._should_finish is ContinueSearchMixin._should_finish
    for row in run["rows"]:
        a._ledger.add(row["claim"],row["station"],[],row["reason"])
        a._reported_count+=1
    obs=SimpleNamespace(episode_id="private",step_count=int(run["rows"][-1]["step"])+1 if run["rows"] else 0,max_steps=300)
    q=a.continuation_quota(obs)
    native_finish=a._reported_count>=a._target_count
    decision=a._should_finish(obs) if not q["pending"] else None
    assert q["pending"] or decision==native_finish
    records.append(dict(task={1:"clock",14:"painting",21:"mirror",32:"door",39:"lamp"}.get(run["ordinal"]),claims=a._reported_count,
                        quota=a._target_count,online_flagged=q["pending"],native_count_finish=native_finish,combined_count_finish=decision))
assert any(r["task"]=="door" and r["combined_count_finish"] is True for r in records)
(HERE/"combined_entry.json").write_text(json.dumps(records,indent=2)+"\n")
(HERE/"station_contract.json").write_text(json.dumps(dict(both_entries_use_station_only_quota=True,
    true_reports_with_semantic_conflict_retaining_quota=conflict_controls),indent=2)+"\n")
