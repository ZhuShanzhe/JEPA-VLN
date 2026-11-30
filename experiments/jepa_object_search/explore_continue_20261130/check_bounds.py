"""Production dispatch and evidence-window controls; no external services."""
import json
from types import SimpleNamespace
from pathlib import Path
import numpy as np
from continue_agent import ContinueSearchMixin

class Parent:
    def _should_finish(self,obs):return self._reported_count>=self._target_count
    def _execute_decider_result(self,obs,result,event,images=None):return {"REPORT_FOUND":6,"GOTO_INSTANCE":1,"FINISH":0}[result.action]
class Test(ContinueSearchMixin,Parent):
    def continuation_quota(self,obs):return self.ledger
    def _continuation_note(self,obs,reason,**unused):self.notes.append(reason)
def fresh():
    a=Test();a._target_mode="many";a._target_count=3;a._reported_count=3;a.notes=[]
    a.ledger={"confirmed":3,"pending":0};obs=SimpleNamespace(episode_id="x",step_count=151,max_steps=300,previous_action=1)
    a._frontier_grid=SimpleNamespace(res=.1,free=np.ones((20,20),bool),semantic_inspected=np.ones((20,20),bool),floor_z=0.)
    a._last_frontier_step=151;a._metric_scale_value=lambda:1.;a._frontier_server_revision={"num_loop_closures":0}
    a.client=SimpleNamespace(get_state=lambda:{"num_loop_closures":0});a._last_motion_failed=False;a._explore_follower=None
    a._last_feed_info={};a.mode="explore"
    return a,obs
a,obs=fresh()
assert a._should_finish(obs) is True
a.ledger=None
assert a._should_finish(obs) is True
a._reported_count=2
assert a._search_needed(obs)
a._reported_count=3;a.ledger={"confirmed":2,"pending":1}
assert a._search_needed(obs)
for action,native in [("REPORT_FOUND",6),("GOTO_INSTANCE",1)]:
    assert a._execute_decider_result(obs,SimpleNamespace(action=action),"event")==native
for growth,views,moves,expected in [(1.1,0,4,True),(0.,2,4,True),(0.,0,5,False),(1.1,2,0,False)]:
    a,obs=fresh();state=a._search_state(obs)
    state.add([0.,0.],103,(0,0.,1.));state.base_area=4.-growth;state.last_observed_step=151
    state.keyframe_places=list(range(views));state.successful_forwards=moves
    assert a._window_admits(obs,state,False)==expected
    if expected:
        assert state.window_start==151 and len(state.visits)==1 and not state.keyframe_places
a,obs=fresh();st=a._search_state(obs);st.add([0.,0.],130,(0,0.,1.));st.visits.extend([np.ones(2),np.ones(2)*2])
st.base_area=1.;st.successful_forwards=4
assert a._window_admits(obs,st,True) and st.window_offset==3
obs.step_count=299
assert not a._window_admits(obs,st,True)
(Path(__file__).resolve().parent/"gate_contract.json").write_text(json.dumps({
 "confirmed_quota_finishes":True,"indeterminate_ledger_cannot_delay_met_quota":True,
 "unsatisfied_quota_does_not_require_pending_claim":True,"native_report_and_instance_steering_preserved":True,
 "window_renews_with_real_moves_and_net_inspection_or_diverse_keyframes":True,
 "renewal_refused_for_static_or_stalled_coverage":True,"tried_sites_survive_renewal":True,
 "final_action_reserved_at_300":True},indent=2)+"\n")
