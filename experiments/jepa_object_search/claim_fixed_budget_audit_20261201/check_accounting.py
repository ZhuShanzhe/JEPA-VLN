"""Synthetic edge cases only; creates no formal score or persistent trajectory."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import score
from common import digest


def check():
    with TemporaryDirectory() as temp:
        base=Path(temp);folder=base/"private/fixed_turn";folder.mkdir(parents=True)
        result=base/"episode.json";(base/"agent").mkdir();ref=base/"ref.json";ref.write_text("{}")
        writes=[{"step":2,"event":k,"reported":2,"quota":2} for k in ("native_quota_finish_suppressed","explicit_finish_replaced")]
        (base/"agent/fixed_budget.jsonl").write_text("\n".join(json.dumps(v) for v in writes))
        def event(t,near,new):
            return dict(step=t,near_targets=near,new_targets=new,is_true_positive=bool(new),is_false_positive=False)
        events=[event(0,[11],[11]),event(1,[22],[22]),event(3,[22,33],[33])]
        e=dict(reached_targets=[11,22,33],found_count=3,approached_target_ids=[11,22,33],steps_taken=4,success=True,
               true_positive_count=3,false_positive_count=0,repeat_report_count=0,report_events=events,all_required_found_step=1,
               paper=dict(episode_definition={"target_object_ids":[11,22,33]},steps=[{"action":i} for i in (6,6,3,6)],
               completion={"termination_reason":"max_steps"},agent_trace={"final_memory":{"report_claims":[{"step":r["step"]} for r in events]}}))
        audit=dict(receipt_sha256=digest(ref),result_sha256="fixture",
            frames={0:{"aligned":True,"pixels":{11:0,22:100,33:0}},1:{"aligned":True,"pixels":{11:0,22:900,33:0}},3:{"aligned":False,"pixels":{11:0,22:0,33:999}}},
            first_near={11:0,22:1,33:3},terminal_only=[],
            target_vis={11:{"any":0,"moderate":2},22:{"any":0,"moderate":1},33:{"any":2,"moderate":None}})
        (folder/"case_1.json").write_text(json.dumps(audit))
        with patch.object(score,"HERE",base),patch.object(score,"receipt_for",return_value=ref),patch.object(score,"evidence",return_value=({"result_sha256":"fixture"},result,e)):
            out=score.analyze("fixed_turn",dict(ordinal=1,quota=2))
        assert out["credited_precredit_moderate"]==1 and out["moderate_along"]==2
        assert (out["credited_seen_on_frame_lower"],out["credited_seen_on_frame_upper"])==(1,2)
        assert out["first_suppressed_stop_step"]==2 and out["intercepted_opportunities"]==1
        assert out["kth_recorded_claim_step"]==1 and out["same_path_prefix_credit"]==2
        assert out["additional_after_suppressed_stop"]==1 and out["first_additional_after_kth_claim"]=={"step":3,"targets":["T03"]}
    print("passed cutoff, repeated suppression, aligned report bounds and no future visibility")


if __name__=="__main__":check()
