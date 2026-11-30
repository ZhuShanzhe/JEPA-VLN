"""Offline replay of closed native trajectories, including a separately labeled stopped prefix."""
import argparse
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import sys

import numpy as np
import habitat_sim as hs
from PIL import Image
from omegaconf import OmegaConf
from habitat.config import read_write
from habitat.config.default_structured_configs import HabitatSimSemanticSensorConfig
from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower
from evaluation.main import run_eval
from evaluation.main.evaluator import _reset_environment, _env_action, _near_target_ids, _snap_position, _geodesic_distance_to_any

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RT=ROOT/"mapping_runtime"
CAM=RT/"pilots/most_live_revisit_20261129"
sys.path.insert(0,str(RT/"analysis/visibility"))
from visibility_replay import view_signature
sys.path.insert(0,str(ROOT/"most_live_comparison"))
from audit import read,save,digest,PANEL,PANEL_HASH,LABEL


def witness(env,item,data,prefix,base_credit,quota,budget):
    """Reproduce the actual prefix, then physically attempt a feasible completion with privileged goals."""
    def replay_prefix():
        _reset_environment(env,item,data)
        for a in prefix:
            if 1<=a<=5:env.step(_env_action(a))
    replay_prefix()
    pf=env.sim.pathfinder
    def at_goal():
        return set(map(int,_near_target_ids(env.sim.get_agent_state().position,item.target_object_ids,item.target_positions,.25,pf,item.view_points)))
    views=[(int(oid),i,np.array(_snap_position(pf,v) or v,np.float32)) for oid,vs in item.view_points.items() for i,v in enumerate(vs)]
    follower=ShortestPathFollower(env.sim,goal_radius=.17,return_one_hot=False,stop_on_error=True)
    actions=[]
    credited=set(base_credit)
    first=None
    seen_reports=[]
    skipped=set()
    dest=None
    stalls=0
    for trial in range(budget*3):
        if len(actions)>=budget:break
        if len(credited)>=quota:
            actions.append(0)
            break
        fresh=at_goal()-credited
        if fresh:
            actions.append(6);credited.update(fresh);seen_reports.append(sorted(fresh))
            if first is None:first=len(actions)
            dest=None
            continue
        p=env.sim.get_agent_state().position
        if dest is None:
            candidates=[(oid,i,v) for oid,i,v in views if oid not in credited and (oid,i) not in skipped]
            if not candidates:break
            q=hs.MultiGoalShortestPath()
            q.requested_start=pf.snap_point(p)
            q.requested_ends=[v for oid,i,v in candidates]
            if not pf.find_path(q):break
            dest=candidates[q.closest_end_point_index]
            stalls=0
        a=follower.get_next_action(dest[2])
        if a not in (1,2,3):
            skipped.add(dest[:2]);dest=None
            continue
        actions.append(int(a))
        env.step(_env_action(a))
        if a==1 and np.linalg.norm(env.sim.get_agent_state().position-p)<.03:
            stalls+=1
            if stalls>=2:skipped.add(dest[:2]);dest=None
    # Second independent execution, with no guidance used in the action sequence.
    replay_prefix()
    actual=set(base_credit)
    verify=[]
    for a in actions:
        if a==6:
            new=at_goal()-actual
            verify.append(sorted(new));actual.update(new)
        elif a!=0:env.step(_env_action(a))
    assert verify==seen_reports and actual==credited
    return dict(suffix_budget=budget,suffix_actions=len(actions),first_new_report_action=first,
                prior_credit=len(base_credit),final_credit=len(actual),finished=bool(actions and actions[-1]==0 and len(actual)>=quota))


def run(case):
    eid=case["episode_id"];n=case["ordinal"];prefix=n==39
    base=read(Path(case["ref"]))
    default=read(Path(base["result"]))
    ds=default["manifest"]["arguments"]
    base_ep,=default["episodes"]
    if prefix:
        stop=read(CAM/"user_stop.json")
        assert stop["recorded_actions"]==264 and stop["ordinal"]==39 and not stop["included_in_scores"]
        start,=(CAM/"comparison/attempts/second"/eid).glob("*/started.json")
        run_dir=RT/"runs"/read(start)["run_id"]
        assert not (CAM/"comparison/accepted/second"/(eid+".json")).exists()
    else:
        ref=read(CAM/"comparison/accepted/second"/(eid+".json"))
        result=Path(ref["result"])
        assert digest(result)==ref["result_sha256"]
        run_dir=result.parent
        ep,=read(result)["episodes"]
    acts=[json.loads(s) for s in (run_dir/"agent/action_trace.jsonl").read_text().splitlines()]
    actions=[r["actual_action"]["id"] for r in acts]
    assert [r["step"] for r in acts]==list(range(len(acts)))
    if prefix:assert len(acts)==264
    else:assert len(acts)==ep["steps_taken"] and actions==[r["action"] for r in ep["paper"]["steps"]]
    reference_positions={}
    for m in re.finditer(r"\[Position\] episode=\S+ step=(\d+) action=(\d+) position=\[([^\]]+)\]",(run_dir/"evaluator.log").read_text(errors="replace")):
        t=int(m[1])-1
        assert actions[t]==int(m[2])
        reference_positions[t]=np.array([float(x) for x in m[3].split(",")])
    assert set(reference_positions)=={t for t,a in enumerate(actions) if a in (1,2,3,4,5)}
    group=Path(ds["dataset_dir"])/case["scene"]
    data=run_eval.load_custom_dataset(*(str(group/(k+".json")) for k in ("episodes","queries","goals")),goal_type="description")
    item,=[x for x in data if x.episode_id==eid];data.episodes=[item]
    scene_root=Path(ds["scene_root"])
    cfg=run_eval.load_habitat_config(ds["config"])
    run_eval.configure_hm3d_scene_root(cfg,scene_root);run_eval.attach_resolved_scene_paths(data,scene_root)
    rgb=cfg.habitat.simulator.agents.main_agent.sim_sensors.rgb
    sem=OmegaConf.structured(HabitatSimSemanticSensorConfig)
    for field in ("hfov","position","orientation"):sem[field]=rgb[field]
    sem.width=sem.height=320
    with read_write(cfg.habitat.simulator):
        cfg.habitat.simulator.agents.main_agent.sim_sensors["semantic"]=sem
        cfg.habitat.simulator.scene=item.scene_id
        cfg.habitat.simulator.habitat_sim_v0.gpu_device_id=-1
    env=run_eval.Env(cfg)
    ids=sorted(map(int,item.target_object_ids))
    assert set(ids)==set(item.view_points) and all(item.view_points.values())
    service=read(CAM/"mapper_process.json")["run"]
    pictures=RT/"runs"/service/"mapping/diagnostics"/(eid+"_frames")
    assert pictures.is_dir()
    sample=set(np.linspace(0,len(acts)-1,12,dtype=int))
    rgb_errors=[];pos_errors=[]
    records=[]
    credit=set()
    try:
        frame=_reset_environment(env,item,data)
        pf=env.sim.pathfinder
        ends={oid:[_snap_position(pf,v) or v for v in item.view_points[oid]] for oid in ids}
        @lru_cache(maxsize=None)
        def distances(pos):
            start=_snap_position(pf,pos) or list(pos)
            d={oid:_geodesic_distance_to_any(pf,start,ends[oid]) for oid in ids}
            near=set(map(int,_near_target_ids(pos,ids,item.target_positions,.25,pf,item.view_points)))
            expected={oid for oid,distance in d.items() if distance is not None and distance<=.25}
            for oid,dist in d.items():
                if dist is None and any(np.linalg.norm(np.asarray(pos)-v)<=.25 for v in item.view_points[oid]):
                    expected.add(oid)
            assert near==expected
            return d,near
        for t,a in enumerate(actions):
            st=env.sim.get_agent_state()
            xy=np.asarray(st.position)
            if not prefix:
                assert np.linalg.norm(xy-ep["paper"]["steps"][t]["position_before"])<.002
            if t in sample and acts[t]["mapping_frame_id"] is not None:
                f=pictures/("rgb_%06d.jpg"%acts[t]["mapping_frame_id"])
                with Image.open(f) as im:err=float(np.abs(view_signature(np.asarray(im))-view_signature(frame["rgb"])).mean())
                assert err<=3.;rgb_errors.append(err)
            d,near=distances(tuple(map(float,xy)))
            old=set(credit)
            if a==6:credit.update(near)
            counts={oid:int((np.asarray(frame["semantic"])==oid).sum()) for oid in ids}
            sensor=st.sensor_states["rgb"]
            records.append(dict(t=t,a=a,p=xy.tolist(),rot=sensor.rotation.components.tolist(),dist=d,pixels=counts,
                            near=sorted(near),before=sorted(old),new=sorted(credit-old)))
            if 1<=a<=5:
                frame=env.step(_env_action(a))
                err=float(np.linalg.norm(env.sim.get_agent_state().position-reference_positions[t]))
                assert err<=.0011,(t,err)
                pos_errors.append(err)
        assert len(rgb_errors)>=4
        last=env.sim.get_agent_state().position.copy()
        end_dist,last_near=distances(tuple(map(float,last)))
        if not prefix:
            assert credit==set(ep["reached_targets"])
            assert {i for r in records for i in r["near"]}==set(ep["approached_target_ids"])
        reached={oid for r in records for oid in r["near"]}
        for r in records:
            assert np.isfinite(r["p"]).all()
        # Count moderate visual exposures under the prior replay protocol.
        moderate=set()
        for oid in ids:
            streak=0
            last_pose=None
            for r in records:
                pose=np.array(r["p"]+r["rot"])
                if r["pixels"][oid]<103:streak=0
                elif not streak or not np.allclose(last_pose,pose,atol=1e-5,rtol=0):streak+=1
                if streak>=2:moderate.add(oid);break
                last_pose=pose
        if not prefix:
            old=read(ROOT/"most_live_comparison/private/live_revisit"/(eid+"_audit.json"))
            assert moderate==set(old["moderate"])
        unseen=set(ids)-reached
        unreported=set(ids)-credit
        per_id={}
        for oid in ids:
            valid=[t for t in range(len(records)) if records[t]["dist"][oid] is not None]
            closest=min(valid,key=lambda t:records[t]["dist"][oid]) if valid else None
            per_id[oid]=dict(closest=round(records[closest]["dist"][oid],3) if closest is not None else None,
                            step_closest=closest,final=round(end_dist[oid],3) if end_dist[oid] is not None else None,
                            max_pixels=max(r["pixels"][oid] for r in records),moderate=oid in moderate,
                            near_frames=sum(oid in r["near"] for r in records),credit=oid in credit)
        q=case["quota"]
        need=max(0,q-len(credit))
        answer=dict(ordinal=n,task=LABEL[n],phase="stopped_prefix" if prefix else "accepted",steps=len(actions),quota=q,
            approaches=len(reached),report_actions=actions.count(6),diagnostic_distinct_at_actual_reports=len(credit),
            reached_unreported=len(reached-credit),exposed_but_not_reached=len(moderate-reached),
            unreported_moderate=len(moderate-credit),remaining_official_eligible_instances=len(unreported),
            minimum_geo_m_to_unreached_views=sorted(per_id[o]["closest"] for o in unseen if per_id[o]["closest"] is not None),
            final_geo_m_to_unreached_views=sorted(per_id[o]["final"] for o in unseen if per_id[o]["final"] is not None),
            no_geodesic_in_all_actual_states=sum(per_id[o]["closest"] is None for o in unseen),
            accepted_missing_quota=None if prefix else need,rgb_reference_frames=len(rgb_errors),
            max_rgb_mae=round(max(rgb_errors),4),max_logged_postmove_error_m=round(max(pos_errors),6))
        answer["report_breakdown"]=dict(with_new=sum(bool(r["new"]) for r in records if r["a"]==6),
            old_only=sum(bool(r["near"]) and not r["new"] for r in records if r["a"]==6),outside=sum(not r["near"] for r in records if r["a"]==6))
        answer["late60"]={}
        positions=np.array([r["p"] for r in records]+[last])
        local=positions-positions[0]
        cells=[tuple(np.floor(p[[0,2]]/.5).astype(int)) for p in local]
        split=len(actions)-60
        pre={oid for r in records[:split] for oid in r["near"]}
        late=records[split:]
        lengths=np.linalg.norm(np.diff(positions,axis=0),axis=1)
        answer["late60"]=dict(total_path_m=round(float(lengths.sum()),3),last60_path_m=round(float(lengths[split:].sum()),3),
               visited_half_m_cells=len(set(cells)),last60_new_half_m_cells=len(set(cells[split:])-set(cells[:split])),
               last60_new_eligible=len({oid for r in late for oid in r["near"]}-pre),
               last60_forward=sum(r["a"]==1 for r in late),last60_forward_under_3cm=int(sum(r["a"]==1 and lengths[r["t"]]<.03 for r in late)))
        answer["reported_view_meets_distance"]=.25
        answer["continuations"]=[]
        if not prefix and need>0:
            branches=[]
            # Replace FINISH before it takes effect, charging every subsequent action incl. REPORT/FINISH.
            if actions[-1]==0:branches.append(("at_finish",len(actions)-1))
            # A second predeclared diagnostic from the historical closest approach to any still-unreached target.
            if any(per_id[o]["closest"] is not None for o in unseen):
                best=min(range(len(records)),key=lambda t:min((records[t]["dist"][oid] for oid in unseen if records[t]["dist"][oid] is not None),default=math.inf))
                if not branches or best!=branches[0][1]:branches.append(("at_closest_approach",best))
            for key,t in branches:
                alternative=witness(env,item,data,actions[:t],records[t]["before"],q,300-t)
                answer["continuations"].append(dict(branch=key,step=t,**alternative))
        save(HERE/"private"/str(n)/"details.json",dict(objects={str(i):r for i,r in per_id.items()},frames=[dict(
             r,dist={str(k):v for k,v in r["dist"].items()},pixels={str(k):v for k,v in r["pixels"].items()}) for r in records]))
        save(HERE/("case_"+str(n)+".json"),answer)
        print(n,answer,flush=True)
    finally:env.close()


if __name__=="__main__":
    os.umask(0o077)
    assert os.environ["LIBGL_ALWAYS_SOFTWARE"]=="1" and digest(PANEL)==PANEL_HASH
    cli=argparse.ArgumentParser();cli.add_argument("ordinal",type=int,choices=tuple(LABEL));a=cli.parse_args()
    for case in read(PANEL)["rows"]:
        if case["ordinal"]==a.ordinal:run(case)
