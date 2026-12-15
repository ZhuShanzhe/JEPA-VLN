"""Scoped implementation of MOST-Bench B.2/B.3. No target data is shared with the policy."""
import os, hashlib, json, inspect, sys
from pathlib import Path
EVAL='079ea2e7d02d6aa839f7bdee99d08a85581a4d2c7b169443c88e77537a3832a8'
def horizontal(agent_position,target_object_ids,target_positions,threshold,pathfinder=None,target_view_points=None):
    assert threshold==0.25 and target_view_points
    x,_,z=map(float,agent_position)
    return [int(i) for i in target_object_ids if any((x-float(p[0]))**2+(z-float(p[2]))**2<=threshold**2 for p in target_view_points[int(i)])]

def change(s,a,b):
    assert s.count(a)==1,(a,s.count(a))
    return s.replace(a,b)

def install():
    from evaluation.main import evaluator as ev
    f=Path(ev.__file__)
    assert hashlib.sha256(f.read_bytes()).hexdigest()==EVAL
    ev.MANY_ALL_STEP_BUDGET=800
    s=inspect.getsource(ev.evaluate)
    s=change(s,'near_targets = _near_target_ids(', 'near_targets = _paper_horizontal(')
    # Stop immediately after the last permitted report, including a miss.
    a='if mode in {"many", "all"}:\n                    if not near_targets:'
    s=change(s,a,'''if mode in {"many", "all"}:
                    assert mode=="many"
                    limit=required_target_count(mode,episode.target_object_ids,target_count=episode.target_count)
                    final_report=stop_count>=limit
                    if not near_targets:''')
    s=change(s,'                        continue\n\n                    _update_claim_quotas', '''                        if final_report:
                            episode_finished=True
                            break
                        continue

                    _update_claim_quotas''')
    s=change(s,'"is_false_positive": bool(over_quota_targets)', '"is_false_positive": not bool(new_targets)')
    i=s.index('                    if over_quota_targets:',s.index('final_report='))
    j=s.index('                    reached_ids.update(new_targets)',i)
    s=s[:i]+'''                    if not new_targets:
                        false_positive_count += 1
                        if final_report:
                            episode_finished=True
                            break
                        continue
'''+s[j:]
    k=s.index('                    continue',s.index('all_required_found_step = step',i))
    s=s[:k]+'''                    if final_report or len(reached_ids)>=limit:
                        episode_finished=True
                        break
'''+s[k:]
    s=change(s,'target_report_count = len(target_report_sequence)','target_report_count = len(report_events)')
    s=change(s,'repeat_report_count = _repeated_report_count(target_report_sequence, claim_quotas)',
             'repeat_report_count = sum(bool(r["near_targets"]) and not r["new_targets"] for r in report_events)')
    env=dict(vars(ev),_paper_horizontal=horizontal)
    exec(compile(s,str(f)+':paper800','exec'),env)
    ev.evaluate=env['evaluate']
    assert ev.episode_step_budget(type('Q',(),{'target_mode':'many'})(),800)==800
    return s

def guard(transport,out):
    # Preserve durable inputs, final responses and holds needed for exact recovery, not per-slot retry logs.
    import request_failover
    request_failover.append=lambda *a,**k:None
    request_failover.mark=lambda *a,**k:None
    if not os.getenv('PAPER_PREFIX'):return
    actual=transport.original._upstream
    def guarded(wire):
        if not (out/'restored.ok').exists():
            raise transport.original.AstraRunBlocked('checkpoint prefix has a different request')
        return actual(wire)
    transport.original._upstream=guarded

def replay_check(out,actions,notes,obs,hash_rgb,action=None):
    if not os.getenv('PAPER_PREFIX'):return
    prev=Path(os.environ['PAPER_PREFIX'])
    def load(name,default):
        p=prev/name
        return json.loads(p.read_bytes()) if p.is_file() else default
    seq=load('executed_actions_private.json',[])
    n=len(actions)
    if n>len(seq):return
    if action is not None:
        if n<len(seq):assert action==seq[n],('checkpoint action mismatch',n)
        return
    if not n:
        assert hash_rgb(obs.rgb)==load('start_private.json',{'rgb_sha':hash_rgb(obs.rgb)})['rgb_sha']
    else:
        proof=load('actual_feedback_private.json',[])
        if n<=len(proof):
            assert notes[-1]==proof[n-1],('checkpoint state mismatch',n)
    if n==len(seq):
        (out/'restored.ok').write_text(str(n))

