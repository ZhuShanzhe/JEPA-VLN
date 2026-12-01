"""Check actual native act() and preserved goal information on genuine archived task states."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from fixed_budget import FixedBudgetTurnAgent,FixedBudgetJepaAgent,MatchedTurnAgent,SharedClaimAgent
from check_dispatch import PANEL,read,RT


def main():
    rows=read(PANEL)['rows']
    result={}
    for arm,base in ((FixedBudgetTurnAgent,MatchedTurnAgent),(FixedBudgetJepaAgent,SharedClaimAgent)):
        a=object.__new__(arm)
        goals=[]
        with tempfile.TemporaryDirectory() as tmp:
            a.output_dir=tmp
            for c in rows:
                r=read(Path(c['ref']));ep,=read(Path(r['result']))['episodes']
                archived=ep['paper']['agent_trace']['decisions'][0]['world_state']
                obs=SimpleNamespace(target_mode='many',step_count=100,max_steps=300)
                a._target_mode='many';a._target_count=c['quota'];a._reported_count=c['quota']
                with patch.object(base,'_build_decider_input',lambda self,obs,local_map=False:(archived,b'map')):
                    state,rgb=a._build_decider_input(obs)
                    assert state['task']['goal']==ep['goal_text']
                    assert state['task']['mode']=='all' and state['task']['original_requested_count']==c['quota']
                    assert {k for k in state if state[k]!=archived[k]}=={'task'} and rgb==b'map'
                    a._reported_count-=1
                    assert a._build_decider_input(obs)[0] is archived
                goals.append(c['ordinal'])
            # Run the real final-budget act() from the native 'reported' state.
            # The omitted live map/VLM work is replaced by a fixed STOP response
            # and a deterministic frontier follower; action recording is observed.
            count=3
            a._reported_count=count;a._target_count=count;a.mode='reported';a._adjusting=False
            a._last_motion_failed=False;a._finish_check_action=None;a._last_feed_info={};a.vlm=SimpleNamespace()
            a.follower=None;a._scanning=False;a._explore_follower=None
            for name in ('_feed_frame','_settle_action_outcomes','_process_queued_picks','_capture_goal_images',
                        '_ensure_caption_task','_capture_pool_world_anchor','_clear_current_target','_log_event'):
                setattr(a,name,lambda *args,**kwargs:None)
            a._last_frontier_step=299;a._last_frontier_clusters=[{'utility':1.}];a._activate_frontier=lambda *args,**kw:True
            a._explore_follow=lambda obs:1
            a._choose_high_level_target=lambda o,e:a._execute_decider_result(o,SimpleNamespace(action='FINISH'),e)
            a._paper_steps=[];a._paper_errors=[];a.target_instance_id=None;a._metric_snapshot={}
            captured=[]
            a._record_and_update=lambda o,action:captured.append(int(action))
            obs=SimpleNamespace(target_mode='many',goal_text='Find exactly three distinct mirror objects.',step_count=299,max_steps=300,
                                episode_id='isolated-contract',target_count=count,previous_action=6)
            action=a.act(obs)
            assert int(action)==1 and captured==[1] and not a._paper_errors and a._paper_steps[-1]["action"]==1
            sent=[json.loads(l)['event'] for l in (Path(tmp)/'fixed_budget.jsonl').read_text().splitlines()]
            assert sent==['native_quota_finish_suppressed','explicit_finish_replaced']
        result[arm.__name__]=dict(goal_states_with_original_goal_map_and_candidates_unchanged=len(goals),
                                  full_native_act_at_step299=int(action),native_action_trace_hook=captured,
                                  stop_events=sent)
    p=Path(__file__).resolve().parent/'dispatch_contract.json'
    p.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
