"""Exercise an observed ambiguous pair, adversarial motion and missing-state retries."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import cv2

from cross_view import CrossViewClaimGate,source
from evaluate import RT,Frames,read

HERE=Path(__file__).resolve().parent


def main():
    cv2.setNumThreads(1)
    receipt,=list((RT/'pilots/opening_verify_first2_20261130c/comparison/accepted/second').glob('4ok*.json'))
    ref=read(receipt); p=Path(ref['result']);ep,=read(p)['episodes']
    tr=ep['paper']['agent_trace']; cs=tr['final_memory']['report_claims']
    client=Frames(RT/'runs'/ref['evidence']['server_run']/'mapping/diagnostics'/(ep['episode_id']+'_frames'))
    a=SimpleNamespace(client=client,output_dir=str(p.parent/'agent'),instance_store=SimpleNamespace(),_instance_goal_index={})
    def restore(c):
        t=c['step']
        a._paper_decisions=[deepcopy(d) for d in tr['decisions'] if d['step']<=t]
        a.instance_store.observations={o['observation_id']:o for o in tr['observations'] if o['step']<=t}
        state=a._paper_decisions[-1]['agent_snapshot']
        a.instance_store.nodes=[SimpleNamespace(iid=n['instance_id'],observation_ids=n['observation_ids']) for n in state['instances']]
        return SimpleNamespace(step_count=t),SimpleNamespace(iid=c['instance_id'],observation_ids=c['observation_ids'])
    g=CrossViewClaimGate(); ob,n=restore(cs[0])
    assert g.assess(a,ob,n)['decision']=='allow'
    g.record_sent(a,ob,n)
    ob,n=restore(cs[1]); r=g.assess(a,ob,n)
    assert r['decision']=='reobserve' and r['evidence']['source']=='observed_rotation_and_registered_features'
    wd=a._paper_decisions[-1]['world_state']
    prior=wd['duplicate_review_pending'][0]['observation_id']
    x=source(a.instance_store.observations[prior]); y=source(a.instance_store.observations[n.observation_ids[0]])
    actions,times,alias=g._history(a,ob.step_count)
    t=times[x[0]]
    assert times[y[0]]==t+1 and actions[t]==2 and x[0] in alias
    translated=g._compare(a,x,y,({**actions,t:1},times,alias))[0]
    opposite=g._compare(a,x,y,({**actions,t:3},times,alias))[0]
    assert translated==opposite=='unknown'
    wd['duplicate_review_pending']=[]
    sticky=g.assess(a,ob,n)
    assert sticky['decision']=='reobserve' and len(g.sent)==1
    obs1,n1=restore(cs[0]); g2=CrossViewClaimGate();g2.record_sent(a,obs1,n1)
    ob,n=restore(cs[1]);a._paper_decisions[-1]['world_state']['duplicate_review_pending']=[]
    assert g2.assess(a,ob,n)['decision']=='allow'
    # Synthetic extra registered box to exercise positive release, not counted as a historical result.
    new_id=max(a.instance_store.observations)+1
    item=deepcopy(a.instance_store.observations[n1.observation_ids[0]])
    item.update(observation_id=new_id,bbox=[10,10,60,60],step=ob.step_count)
    a.instance_store.observations[new_id]=item
    n.observation_ids=[*n.observation_ids,new_id]
    separated=g.assess(a,ob,n)
    assert separated['decision']=='allow' and len(g.sent)==1
    result=dict(same_view_native_capture_alias_verified=True,observed_recheck=r['evidence'],
                wrong_motion_direction=opposite,translation=translated,disappearing_pending=sticky['reason'],
                same_frame_distinct_synthetic_release=separated['decision'],sent_reference_count_after_rechecks=1,
                independently_unlinked_without_transitive_evidence='allow',paid_calls=0)
    (HERE/'retry_contract.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=='__main__':
    main()
