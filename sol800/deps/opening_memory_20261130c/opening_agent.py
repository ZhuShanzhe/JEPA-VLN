"""Add evidence-linked inspection sites to the normal native frontier table and action API."""
import math,os,sys
from pathlib import Path
import numpy as np
from opening_memory import OpeningMemory,rgb_has_detail
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'jepa_reid_v21/detector'))
from proposal_worker import ProposalWorker
from agents.nav_agent import NavAgent

class OpeningMemoryMixin:
    def _opening_state(self,obs):
        if getattr(self,'_opening_episode',None)!=obs.episode_id:
            self._opening_episode=obs.episode_id;self._opening=OpeningMemory()
            self._opening_last_feed=None;self._opening_error=None;self._opening_active=None;self._opening_look=None
        return self._opening
    def _feed_frame(self,obs):
        result=super()._feed_frame(obs)
        memory=self._opening_state(obs);t=int(obs.step_count)
        memory.update(t,getattr(obs,'previous_action',None),self._last_motion_failed)
        if t%2 or self._opening_last_feed==t:return result
        self._opening_last_feed=t
        if self._opening_error:return result
        try:
            rgb=np.asarray(obs.rgb)[...,:3]
            if not rgb_has_detail(rgb):return result
            if not hasattr(self,'_opening_worker'):
                self._opening_worker=ProposalWorker(ROOT/'b_verification/env/bin/python',ROOT,os.getenv('OPENING_DEVICE','cuda'),mode='base')
            boxes=self._opening_worker.detect(np.ascontiguousarray(rgb),'doorway. open door. corridor opening')
            h,w=rgb.shape[:2]
            memory.ingest([dict(xyxy=np.clip(np.asarray(b['xyxy'],float)/[w,h,w,h],0,1).tolist(),score=float(b['score'])) for b in boxes])
        except (OSError,RuntimeError,ValueError,TimeoutError,EOFError) as e:
            self._opening_error=type(e).__name__
            self._log_event('RGB opening detector unavailable: '+self._opening_error)
        return result
    def _ensure_decision_map_snapshot(self,obs,force=False):
        super()._ensure_decision_map_snapshot(obs,force)
        self._add_openings(obs)
    def _add_openings(self,obs):
        memory=self._opening_state(obs)
        native=[c for c in self._last_frontier_clusters if c.get('reason')!='opening_reinspection']
        self._last_frontier_clusters=native.copy()
        if getattr(self,'_last_decision_snapshot_step',None)!=obs.step_count:return
        scale=getattr(self,'_frontier_scale',None) or self._metric_scale_value()
        if not scale or self._frontier_grid is None or not np.isclose(float(scale)*self._frontier_grid.unit_per_m,1,rtol=.01):return
        pose=self._frontier_pose if self._frontier_pose is not None else self._estimated_current_pose()
        options=memory.options(self._frontier_grid,pose,scale,int(obs.max_steps)-int(obs.step_count))
        for c in options:
            # Keep native ID numbering; do not add a duplicate endpoint.
            if not any(np.linalg.norm(c['world']-np.asarray(n['world'][:2]))*scale<.4 for n in self._last_frontier_clusters):
                self._last_frontier_clusters.append(c)
    def _build_decider_input(self,obs,local_map=False):
        state,image=super()._build_decider_input(obs,local_map)
        found=[]
        for idx,c in enumerate(self._last_frontier_clusters):
            if c.get('reason')=='opening_reinspection':
                found.append(dict(id=f'f{idx}',source_steps=c['evidence_steps'],route_m=round(c['path_cost_m'],2)))
        if found:
            state=dict(state)
            branches=list(state.get('frontier_branches') or [])
            for row in found:
                cluster=self._last_frontier_clusters[int(row['id'][1:])]
                branches.append(dict(id=cluster['branch_id'],frontier_ids=[row['id']],path_cost_m=row['route_m'],novelty='remembered_rgb_opening'))
            state['frontier_branches']=branches
            state['remembered_opening_options']={'options':found,'instruction':'These GOTO_FRONTIER options approach a previously seen possible doorway or side opening along mapped free ground. Reinspect any promising unexplored side. An opening is not a confirmed target or a certified passage.'}
        return state,image
    def _activate_frontier(self,obs,cluster,source):
        self._opening_active=None;self._opening_look=None
        ret=super()._activate_frontier(obs,cluster,source)
        if getattr(self,'_explore_follower',None) is not None and cluster.get('reason')=='opening_reinspection':
            self._opening_state(obs).tried.append((int(obs.step_count),np.asarray(cluster['odom']).copy()))
            self._opening_active=(self._explore_follower,float(cluster['terminal_yaw']))
        return ret

    def _opening_turn(self,obs):
        state=getattr(self,'_opening_look',None)
        if state is None:return None
        t=int(obs.step_count)
        if self.mode!='explore' or getattr(self,'target_instance_id',None) is not None or t>=int(obs.max_steps)-1:
            self._opening_look=None;return None
        if state['last'] is not None:
            if t==state['last']:return state['action']
            actual=getattr(obs,'previous_action',None)
            if t!=state['last']+1 or actual!=state['action']:
                self._opening_look=None;return None
            state['yaw']+=math.pi/6*(1 if actual==2 else -1)
        err=math.remainder(state['goal']-state['yaw'],2*math.pi)
        if abs(err)<=math.radians(15) or state['turns']>=6:
            self._opening_look=None;return None
        state['last']=t;state['turns']+=1;state['action']=2 if err>0 else 3
        return state['action']
    def _explore_follow(self,obs):
        turn=self._opening_turn(obs)
        if turn is not None:return turn
        active=getattr(self,'_opening_active',None)
        follow=super()._explore_follow(obs)
        if active and follow is None:
            self._opening_active=None
            follower,yaw=active
            if self._explore_follower is None and follower.distance_to_goal()<=follower.reach:
                self._opening_look=dict(yaw=follower.yaw,goal=yaw,turns=0,last=None,action=None)
                return self._opening_turn(obs)
        return follow
    def _explore_action(self,obs):
        turn=self._opening_turn(obs)
        return turn if turn is not None else super()._explore_action(obs)
class OpeningMemoryAgent(OpeningMemoryMixin,NavAgent):
    pass




