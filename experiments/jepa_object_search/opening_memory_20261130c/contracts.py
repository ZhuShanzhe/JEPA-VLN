"""Exercise actual mixin hooks against the native-style world-state/route contract, including refusals."""
from pathlib import Path
from types import SimpleNamespace
import json,sys
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent
sys.path.insert(0,str(R/'explore_continue_20261130'))
from check_physical import host
from opening_agent import OpeningMemoryMixin
from opening_memory import OpeningMemory,rgb_has_detail
class Scaffold:
    def _ensure_decision_map_snapshot(self,obs,force=False):self._last_decision_snapshot_step=obs.step_count
    def _build_decider_input(self,obs,local_map=False):
        self._ensure_decision_map_snapshot(obs,local_map)
        return dict(frontiers=[dict(id=f'f{i}') for i in range(len(self._last_frontier_clusters))],frontier_branches=[]),None
class Integrated(OpeningMemoryMixin,Scaffold):pass
def main():
    from route_replay import read,load
    env,item,ep,meta,regs,result=load();env.close()
    rows=[json.loads(l) for l in (result.parent/'agent/action_trace.jsonl').read_text().splitlines()]
    ds=next(json.loads(l) for l in (result.parent/'agent/decision_trace.jsonl').read_text().splitlines() if json.loads(l)['step']==150)
    old,num,scale=host(150,R/'explore_continue_20261130/private/snapshot_150.npz',ds,True)
    new=Integrated();new.__dict__.update(old.__dict__)
    obs=SimpleNamespace(episode_id='contract',max_steps=300,step_count=150)
    new._frontier_scale=scale
    m=new._opening_state(obs);pred=read(H/'private/rgb_21.json')
    for row in rows[:151]:
        t=row['step'];m.update(t,(row['previous_action'] or {}).get('id'),row['last_motion_failed'])
        if pred.get(str(t)):m.ingest(pred[str(t)])
    a,_=new._build_decider_input(obs);b,_=new._build_decider_input(obs)
    assert a==b
    opts=a['remembered_opening_options']['options']
    assert len(opts)>0 and set(z['id'] for z in opts).issubset(z['id'] for z in a['frontiers'])
    assert all(any(o['id'] in q['frontier_ids'] for q in a['frontier_branches']) for o in opts)
    oldrays=list(m.rays);m.rays=[q for q in oldrays if q['t']==146]
    single=len(m.options(new._frontier_grid,new._frontier_pose,scale,150));assert single==0
    m.rays=oldrays
    terminal=m.options(new._frontier_grid,new._frontier_pose,scale,1);assert not terminal
    m.update(186,1);assert not m.rays and not m.options(new._frontier_grid,new._frontier_pose,scale,114)
    assert not rgb_has_detail(np.zeros((128,128,3),dtype='uint8'))
    before=len(new._last_frontier_clusters);obs.episode_id='other';state,_=new._build_decider_input(obs)
    assert 'remembered_opening_options' not in state
    out=dict(repeated_build_same_ids=True,all_new_ids_in_frontier_actions_and_branches=True,
             repeated_same_camera_only=single,options_after_ttl=0,options_after_reset=0,one_step_left=0,uniform_image_rejected=True)
    (H/'interface.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
