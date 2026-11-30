"""Compare native report transactions and finish decisions on accepted archive snapshots."""
from collections import Counter
import hashlib
import inspect
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "explore_continue_20261130"))
from agents.nav_agent import NavAgent
from agents.instance_store import InstanceMemory, InstanceNode
from benchmark_api import Action
from subquota_agent import ContinuedSearchAgent, NativeContinuedSearchAgent
import evidence_continue_agent as compatibility


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def get(path):
    return json.loads(path.read_bytes())


METHODS = ("_tool_propose_candidates", "_register_picked_candidates", "_tool_commit_candidates",
           "_report_found", "_build_decider_input", "_decider_should_finish",
           "_should_finish", "_allon_finish_trigger", "_feed_frame", "act")


def contracts():
    checks = {}
    for cls in (NativeContinuedSearchAgent, ContinuedSearchAgent):
        assert getattr(compatibility, cls.__name__) is cls
        assert all(getattr(cls, name) is getattr(NavAgent, name) for name in METHODS)
        assert all(not hasattr(cls, name) for name in
                   ("continuation_quota", "_report_note", "_annotate_report_review"))
        a = object.__new__(cls)
        a._target_mode = "many"
        a._target_count = 3
        a.mode = "explore"
        obs = SimpleNamespace(episode_id="control", step_count=11, max_steps=300)
        probes = []
        a._try_continuation = lambda o, trigger: probes.append(trigger) or int(Action.TURN_LEFT)
        a._limited_frontier_supply = lambda: True
        for count in (2, 3, 4):
            a._reported_count = count
            assert a._should_finish(obs) == (count >= 3)
            result = SimpleNamespace(action="FINISH")
            assert a._execute_decider_result(obs, result, "control") == int(Action.FINISH)
            assert not probes
        a._reported_count = 2
        result = SimpleNamespace(action="EXPLORE")
        assert a._execute_decider_result(obs, result, "control") == int(Action.TURN_LEFT)
        assert probes == ["no_novel_frontier"]
        checks[cls.__name__] = {"native_method_bindings": list(METHODS), "explicit_finish_all_counts": True,
                                 "limited_exploration_before_quota": True, "ledger_import": False}
    blacklist={"report_agent","conservative_agent","advisory_prompt_agent","review_agent","identity_evidence","semantic_channel"}
    assert not blacklist.intersection(sys.modules)
    return checks


def make_host(cls, ep):
    a = object.__new__(cls)
    a.instance_store = InstanceMemory()
    a._instance_goal_index = {}
    a._goal_found = set()
    a._events = []
    a._reported_count = 0
    a._scanning = False
    a._no_hit_queries = 0
    a.report_near_dist_m = 1.0
    a._target_mode = ep["target_mode"]
    a._target_count = ep["required_target_count"]
    return a


def archive_case(ref,group):
    raw=get(ref)
    p=Path(raw["result"])
    assert digest(p)==raw["result_sha256"]
    ep,=get(p)["episodes"]
    tr=ep["paper"]["agent_trace"]
    claims = tr["final_memory"]["report_claims"]
    actions = {r["step"]:r["action"] for r in ep["paper"]["steps"]}
    events = {e["step"]:e for e in ep["report_events"]}
    decisions={r["step"]:r for r in tr["decisions"]}
    hosts=[make_host(cls,ep) for cls in (NavAgent,NativeContinuedSearchAgent,ContinuedSearchAgent)]
    row_stats=Counter()
    rows=[]
    for c in claims:
        t = c["step"]
        iid = c["instance_id"]
        d = decisions.get(t,{})
        state = d.get("world_state",{})
        nav = state.get("navigation",{})
        active = nav.get("active_target") or {}
        active_id=active.get("id") if active.get("type")=="instance" else None
        candidate = next((r for r in state.get("instances",[]) if r.get("id")==iid),{})
        distance=candidate.get("dist_m",active.get("distance_m") if active_id==iid else None)
        geometry = "active" if active_id==iid else "near" if distance is not None and distance<=1. else "snapshot_missing_or_mismatch"
        snap=d.get("agent_snapshot") or {}
        at_time=next((x for x in snap.get("instances",[]) if x.get("instance_id")==iid),None)
        source_ids=c["observation_ids"]
        if at_time is not None:
            assert set(source_ids)==set(at_time["observation_ids"])
            goal_index=at_time.get("goal_index")
        else:goal_index=None
        audit=[]
        obs=SimpleNamespace(episode_id=ep["episode_id"],step_count=t,max_steps=ep["max_steps_budget"])
        for a in hosts:
            a._last_observation=obs
            a.mode="nav" if active_id is not None else "explore"
            node=InstanceNode(iid,[0,0,0],observation_ids=source_ids)
            a.instance_store.nodes.append(node)
            a.target_instance_id=active_id
            a._instance_distance_m=lambda n:distance
            if goal_index is not None:a._instance_goal_index[iid]=goal_index
            # Missing historical geometry is a structural comparison only. Do
            # not force the agent to issue an archived claim on an invented pose.
            result=SimpleNamespace(action="REPORT_FOUND",target_id=iid)
            act=a._execute_decider_result(obs,result,"registered_archive_request")
            audit.append((act,a._reported_count,node.reported,sorted(a._goal_found),
                          [v.as_dict() for v in a.instance_store.report_claims]))
        assert audit[0]==audit[1]==audit[2]
        if geometry=="snapshot_missing_or_mismatch":
            assert not audit[0][2]
            # Preserve official previous-state count for comparing the next opportunity.
            for a in hosts:
                a.instance_store.claim(node=a.instance_store.get(iid),step=t)
                a._reported_count+=1
        else:
            assert audit[0][0]==actions[t]==int(Action.TARGET_FOUND)
            assert audit[0][-1][-1]==c
        row_stats[geometry]+=1
        e=events[t]
        row_stats["new_opportunity" if e["new_targets"] else "no_new_opportunity"]+=1
        row_stats["official_fp"]+=int(bool(e["is_false_positive"]))
        fp,near,new = bool(e["is_false_positive"]),len(e["near_targets"]),len(e["new_targets"])
        rows.append({"step":t,"geometry":geometry,"internal_candidate":iid,"near":near,"new":new,
                     "official_fp":fp,"report_distance_m":round(e["report_ne"],3) if e.get("report_ne") is not None else None})
    assert len(events)==len(claims)
    # many has a deterministic native count condition. all-mode uses a live VLM/geometric
    # decision; verify identical function binding rather than issuing invented API requests.
    checks=0
    if ep["target_mode"]=="many":
        for count in [0]+[i+1 for i in range(len(claims))]:
            for a in hosts:a._reported_count=count
            stop=[a._should_finish(None) for a in hosts]
            assert stop==[count>=ep["required_target_count"]]*3
            checks+=1
    return dict(group=group,stats=row_stats,rows=rows,episode=ep["episode_id"],finish_checks=checks,
                found=ep["found_count"],quota=ep["required_target_count"],finish=ep["finish_step"])


def main():
    binding=contracts()
    runtime=ROOT/"mapping_runtime"
    panel=get(runtime/"pilots/jepa_round1_five_20261120/panel.json")["rows"]
    dev={r["episode_id"]:r["ordinal"] for r in panel}
    natives=runtime/"batch/campaigns/native_20261115/accepted/native"
    adapted=runtime/"pilots/most_live_revisit_20261129/comparison/accepted/second"
    groups={};diagnosis=[]
    for folder in (natives,adapted):
        for ref in sorted(folder.glob("*.json")):
            ordinal=dev.get(ref.stem)
            group=("native_development" if ordinal else "native_holdout") if folder==natives else "adapted_development"
            c=archive_case(ref,group)
            s=groups.setdefault(group,Counter())
            s.update(c["stats"])
            s.update(episodes=1,reports=len(c["rows"]),native_count_finish_checks=c["finish_checks"])
            if ordinal in (1,21):
                diagnosis.append({k:c[k] for k in ("group","rows","quota","found","finish")}|{"task":"clock" if ordinal==1 else "mirror"})
    result=dict(bindings=binding,groups=groups,diagnostic_events=diagnosis,
             native_agent_module_sha256=digest(Path(inspect.getfile(NavAgent))),
             original_instance_store_sha256=digest(Path(inspect.getfile(InstanceMemory))))
    (HERE/"native_replay.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(groups))


if __name__=="__main__":main()
