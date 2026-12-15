from collections import Counter
from pathlib import Path
import json,math
def credits(events,q):
    found=set();fp=dup=empty=mixed=0;first=met=None
    for r in events:
        near=set(map(int,r['near_targets'])); new=near-found
        assert new==set(map(int,r['new_targets']))
        if not new:
            fp+=1;dup+=int(bool(near));empty+=int(not near)
        else:
            mixed+=int(bool(near&found))
            if first is None:first=r['step']+1
        found.update(new)
        if len(found)>=q and met is None:met=r['step']+1
    tp=min(q,len(found));p=tp/(tp+fp) if tp+fp else 0.;rec=tp/q
    return dict(sr=int(tp==q),precision=p,recall=rec,f1=(2*p*rec/(p+rec) if p+rec else 0.),
        tp=tp,fp=fp,empty=empty,duplicate_only=dup,mixed_valid=mixed,distinct=len(found),reports=len(events),
        first_credit_step=first,completion_step=met)
def summarize(ep,new=True):
    q=ep['required_target_count'];steps=ep['paper']['steps'];a=[x['action'] for x in steps]
    assert len(a)==ep['steps_taken'] and all(x in (0,1,2,3,4,5,6,9) for x in a)
    ev=ep['report_events'];assert [r['step'] for r in ev]==[i for i,k in enumerate(a) if k==6]
    m=credits(ev,q)
    if new:
        assert ep['max_steps_budget']==800 and ep['action_protocol']=='goat' and ep['target_mode']=='many'
        assert not ep['timed_out'] and ep['paper']['status']=='ok' and 0<len(a)<=800
        assert ep['failure_reason'] in ('max_steps',None,'incomplete_finish')
        assert m['reports']<=q and (len(a)==800 or m['completion_step'] or len(ev)==q or a[-1] in (0,9))
        assert m['completion_step'] in (None,len(a)) and (len(ev)<q or ev[-1]['step']+1==len(a))
        assert m['fp']==ep['false_positive_count'] and m['tp']==ep['true_positive_count']
        assert all(abs(float(ep[k])-m[k])<1e-6 for k in ['precision','recall','f1','sr'])
        assert all(bool(x['is_false_positive'])== (not x['new_targets']) for x in ev)
    stop='quota' if m['sr'] else 'report_limit' if len(ev)>=q else 'steps' if len(a)==800 else 'early_finish'
    counts=Counter(a)
    m.update(steps=len(a),quota=q,end=stop,forward=counts[1],turn_left=counts[2],turn_right=counts[3],look_up=counts[4],
        look_down=counts[5],finish=counts[0]+counts[9],distance_m=ep['trajectory_length'],approached=len(set(ep['approached_target_ids'])),
        budget=ep['max_steps_budget'],elapsed_s=ep.get('episode_elapsed_seconds'))
    m.update({'at300_'+k:v for k,v in credits([r for r in ev if r['step']<300],q).items()})
    m['at300_steps']=min(len(a),300)
    return m
def diagnostics(t,n):
    d=t/'output'/f'case{n}_policy'/'agent'
    def records(f):
        if (d/f).is_file():
            for l in (d/f).read_bytes().splitlines():
                if l.strip():yield json.loads(l)
    events=Counter(x['event'] for x in records('native_route_private.jsonl'))
    modes=Counter(str(x.get('agent_mode')) for x in records('action_trace.jsonl'))
    return dict(route_events=events,action_modes=modes)
if __name__=='__main__':
    def event(s,a,b):return dict(step=s,near_targets=a,new_targets=b)
    e=[event(0,[1,2],[1,2]),event(1,[1,2],[]),event(2,[2,3],[3]),event(4,[],[])]
    m=credits(e,4)
    assert (m['tp'],m['fp'],m['duplicate_only'],m['mixed_valid'],m['precision'],m['recall'])==(3,2,1,1,.6,.75)
    assert credits([],2)['f1']==0 and credits(e[:1],1)['tp']==1
    print('metric tests OK')
