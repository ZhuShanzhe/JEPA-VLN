import json,sys,math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent;E=R/'explore_continue_20261130'
sys.path[:0]=[str(E),str(R/'mirror_branch_20261130b')]
from check_physical import host,CheckAgent
from opening_agent import OpeningMemoryMixin
from geometry import load
from evaluation.main.evaluator import _env_action,_geodesic_distance_to_any,_snap_position
import quaternion
class Fixture(OpeningMemoryMixin,CheckAgent):pass
def read(p):return json.loads(p.read_bytes())
def main():
    env,item,ep,meta,regions,result=load()
    try:
        actions=[json.loads(l) for l in (result.parent/'agent/action_trace.jsonl').read_text().splitlines()]
        dec=next(json.loads(l) for l in (result.parent/'agent/decision_trace.jsonl').read_text().splitlines() if json.loads(l)['step']==150)
        steps=ep['paper']['steps'];t=150
        missing=set(item.target_object_ids)-set(ep['reached_targets'])
        boxes=read(H/'private/rgb_21.json')
        obs=SimpleNamespace(episode_id='mirror_replay',step_count=t,max_steps=300)
        def boot():
            a,_,scale=host(t,E/'private/snapshot_150.npz',dec,True);a.__class__=Fixture
            a._last_decision_snapshot_step=t;a._frontier_scale=scale
            m=a._opening_state(obs)
            for row in actions[:151]:
                k=row['step'];previous=steps[k-1]['action'] if k>0 else None
                m.update(k,previous,row['last_motion_failed'])
                if str(k) in boxes and boxes[str(k)]:m.ingest(boxes[str(k)])
            n=len(a._last_frontier_clusters);a._add_openings(obs)
            return a,n
        a,n=boot()
        options=a._last_frontier_clusters[n:]
        summary=dict(archived_native_rows=len(dec['world_state']['frontiers']),reconstructed_native_rows=n,
            additional_rows=len(options),memory_keys=len(a._opening.rays),observed_real_selections=[],policy_choice='no new high-level call; test each option by its native fN ID',
            semantics_to_policy=False)
        vp=np.load(R/'mirror_branch_20261130b/private/viewpoints.npz')
        visible=vp['pos'][vp['pixels'].max(axis=1)>=103].astype('float32')
        gates=np.asarray([pt for i in missing for pt in item.view_points[i]],dtype='float32')
        def dist(p,goals):return round(_geodesic_distance_to_any(env.sim.pathfinder,_snap_position(env.sim.pathfinder,p) or list(p),list(goals)),3)
        for j,c in enumerate(options):
            obs.step_count=t;a,n=boot();mem=a._opening
            from evaluation.main.evaluator import _reset_environment
            # Restore from identical accepted original prefix; replay official action IDs in simulator.

            # For repeats release and reload the real episode, with its original camera.
            if j:
                env.close();env,item,ep,meta,regions,result=load()
            for s in steps[:t]:
                if 1<=s['action']<=5:env.step(_env_action(s['action']))
            assert np.linalg.norm(env.sim.get_agent_state().position-steps[t]['position_before'])<.002
            applied=a._apply_decider_steering_impl(obs,SimpleNamespace(action='GOTO_FRONTIER',target_id=f'f{n+j}'))
            assert applied and mem.tried and a._explore_follower
            # Map is a frozen RGB reconstruction. Seed original native follower from its estimated current pose;
            # subsequent commanded odometry as in native follower when no newer mapper poses exist.
            follower=a._explore_follower
            follower.x,follower.y,follower.yaw=map(float,a._frontier_pose)
            start=env.sim.get_agent_state().position.copy()
            door_id,=[i for i,(lbl,reg) in regions.items() if reg==regions[next(iter(missing))][1] and lbl=='door']
            center=next(o for o in env.sim.semantic_scene.objects if o is not None and int(o.id.split('_')[-1])==door_id).aabb.center()
            door_delta=np.asarray(center)[[0,2]]-start[[0,2]]
            cam=env.sim.get_agent_state().rotation
            forward=quaternion.rotate_vectors(cam,[0,0,-1])[[0,2]]
            trueyaw=math.atan2(forward[1],forward[0]);mappose=np.array(a._frontier_pose)
            rel=np.asarray(c['world'])-mappose[:2]
            heading=trueyaw-(math.atan2(rel[1],rel[0])-mappose[2])
            door_error=abs(math.degrees(math.remainder(heading-math.atan2(door_delta[1],door_delta[0]),2*math.pi)))
            positions=[];pix=0;ev=[];reason='local_budget';after=start
            obs.previous_action=None
            for k in range(35):
                obs.step_count=t+k;act=a._explore_follow(obs)
                if act is None:reason='arrived';break
                before=env.sim.get_agent_state().position.copy()
                im=env.step(_env_action(act));after=env.sim.get_agent_state().position.copy()
                distance=float(np.linalg.norm(after-before))
                num=max(int((im['semantic']==z).sum()) for z in missing)
                obs.previous_action=act
                positions.append(after.tolist());ev.append(dict(a=int(act),d=round(distance,3),pixels=num))
                pix=max(pix,num)
                if act==1 and distance<.1:reason='physical_stall';break
            summary['observed_real_selections'].append(dict(id=f'f{n+j}',source_steps=c['evidence_steps'],
              planned_path_m=round(c['path_cost_m'],3),actions=len(ev),motion_m=round(sum(z['d'] for z in ev),3),
              stop=reason,peak_missing_mirror_pixels=pix,relative_endpoint_angle_to_door_deg=round(door_error,1),
              visible_distance_before=dist(start,visible),visible_distance_after=dist(after,visible),
              visible_distance_native_at_equal_actions=dist(steps[t+len(ev)]['position_before'],visible),
              report_view_distance_before=dist(start,gates),report_view_distance_after=dist(after,gates),
              report_view_distance_native_at_equal_actions=dist(steps[t+len(ev)]['position_before'],gates)))
            (H/'private'/f'choice_{j}.json').write_text(json.dumps(dict(positions=positions,events=ev)))
        print(summary,flush=True);(H/'route_replay.json').write_text(json.dumps(summary,indent=2)+'\n')
    finally:env.close()
if __name__=='__main__':main()
