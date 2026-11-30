"""Exercise the real agent's reporting hook using archived source frames, with no remote service calls."""
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import hashlib
import json
import cv2
from agents.instance_store import InstanceMemory,InstanceNode,ObservationRecord
from conservative_agent import NativeStationEvidenceAgent
from report_agent import NativeReportRecheckAgent
from review_agent import NativeIndependentReviewAgent
from semantic_channel import SemanticChannel

HERE=Path(__file__).resolve().parent
M=HERE.parent/"mapping_runtime"


def build(cls,path):
    a=object.__new__(cls)
    a.instance_store=InstanceMemory();a._last_observation=None
    a._reported_count=0;a._no_hit_queries=0;a._scanning=False;a._events=[]
    a.output_dir=str(path);a._instance_goal_index={};a._goal_found=set()
    a.report_near_dist_m=1.;a.mode="nav";a._paper_decisions=[]
    a._clear_report_evidence()
    return a


class Frames:
    def __init__(self,root):
        self.root=root

    def get_frame_image(self,fid):
        p=self.root/("rgb_%06d.jpg"%fid)
        if not p.is_file():return {"found":False},b""
        ok,j=cv2.imencode(".jpg",cv2.imread(str(p)),[cv2.IMWRITE_JPEG_QUALITY,85])
        return {"found":ok},j.tobytes()


def archive_receipt(ref,cls,output,worker):
    doc=json.loads(ref.read_bytes())
    payload=Path(doc["result"]).read_bytes()
    assert hashlib.sha256(payload).hexdigest()==doc["result_sha256"]
    e,=json.loads(payload)["episodes"]
    eid=e["episode_id"]
    tr=e["paper"]["agent_trace"]
    lookup={o["observation_id"]:o for o in tr["observations"]}
    claims={c["step"]:c for c in tr["final_memory"]["report_claims"]}
    out=output/(cls.__name__+"_"+eid)
    out.mkdir(parents=True)
    a=build(cls,out);a._report_semantic=worker
    a.client=Frames(M/"runs"/doc["evidence"]["server_run"]/"mapping/diagnostics"/(eid+"_frames"))
    actions=[];previous=None;quotas=[]
    ds={x["step"]:x for x in tr["decisions"]}
    for st in e["paper"]["steps"]:
        t=st["step"]
        obs=SimpleNamespace(step_count=t,previous_action=previous,max_steps=e["max_steps_budget"],goal_text=e["goal_text"])
        a._station_at(obs);previous=st["action"]
        if t in ds:a._paper_decisions.append(ds[t])
        if t not in claims:continue
        a._last_observation=obs;c=claims[t];iid=c["instance_id"]
        for i in c["observation_ids"]:
            o=lookup[i];assert o["step"]<=t
            a.instance_store.observations[i]=ObservationRecord(i,[0,0,0],text=o["text"],frame_id=o["frame_id"],
                  step=o["step"],candidate_id=o["candidate_id"],pixel=o["pixel"],bbox=o["bbox"])
        node=InstanceNode(iid,[0,0,0],observation_ids=c["observation_ids"])
        a.instance_store.nodes.append(node)
        # Archived requests already passed the native active/near condition;
        # enter the real active-report branch to test the transaction and quota interface only.
        a.target_instance_id=iid
        ret=a._report_found(iid);actions.append(ret)
        assert ret==st["action"]==6 and node.reported
        quotas.append(a.continuation_quota(obs))
    logged=[]
    f=out/"report_evidence.jsonl"
    if f.is_file():
        logged=[(r["step"],r["reason"]) for r in map(json.loads,f.read_text().splitlines())
                if r["stage"]=="independent_source_review" and r["reason"]]
    return dict(native_emissions=actions,quota_history=quotas,requests_for_independent_evidence=logged)


def bounded(output):
    a=build(NativeReportRecheckAgent,output)
    for i in (1,2):
        a.instance_store.nodes.append(InstanceNode(i,[0,0,0]))
    seq=[]
    for step,iid,prev in ((0,1,None),(1,2,6),(2,2,2)):
        a.target_instance_id=iid
        a._last_observation=SimpleNamespace(step_count=step,previous_action=prev,max_steps=20,goal_text="")
        seq.append(a._report_found(iid))
    assert seq==[6,2,6]
    assert a._reported_count==2 and a.continuation_quota(None)=={"confirmed":1,"pending":1}
    return seq


def main():
    ids=json.loads((M/"pilots/jepa_round1_five_20261120/panel.json").read_bytes())["rows"]
    native=M/"batch/campaigns/native_20261115/accepted/native"
    adapted=M/"pilots/most_live_revisit_20261129/comparison/accepted/second"
    summary={"native":{}, "adapted":{}}
    channel=SemanticChannel()
    with TemporaryDirectory(dir=HERE) as temp:
        base=Path(temp)
        for arm,source in (("native",native),("adapted",adapted)):
            for row in ids:
                p=source/(row["episode_id"]+".json")
                if not p.exists():continue
                results={}
                for cls in (NativeStationEvidenceAgent,NativeIndependentReviewAgent):
                    results[cls.__name__]=archive_receipt(p,cls,base/arm,channel)
                summary[arm][row["ordinal"]]=results
        assert not channel.disabled
        assert len(summary["adapted"][1]["NativeIndependentReviewAgent"]["requests_for_independent_evidence"])==1
        assert len(summary["adapted"][21]["NativeIndependentReviewAgent"]["requests_for_independent_evidence"])==1
        assert not summary["adapted"][32]["NativeIndependentReviewAgent"]["requests_for_independent_evidence"]
        summary["one_turn_bounded"]=bounded(base)
    channel.close()
    (HERE/"native_interface.json").write_text(json.dumps(summary,indent=2))
    print("Verified original native TARGET_FOUND emissions, quota hooks, and one bounded optional recheck.")


if __name__=="__main__":main()
