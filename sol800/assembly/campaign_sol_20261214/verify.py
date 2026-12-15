"""Record completed live evaluation only. No simulator, model or action playback."""
from build import *
from metrics import summarize,diagnostics
from log_health import audit_logs
def extra(ep):
    return {k:ep.get(k) for k in ('osr','coverage','report_conversion','missed_target_min_distance_mean',
        'spl_multi','target_report_count','repeat_report_count','stop_count','failure_reason','finished_by_agent')}
def record(n):
    info=read(folder(n)/'release_live.json');t=trial(n);row=rows()[n-1]
    assert t.resolve()==t and read(t/'finished.json')['official_natural_end']
    proto=read(t/'protocol_private.json');live=read(t/'start_live.json')
    assert proto['case']==live['case']==n and proto['quota']==row['quota'] and proto['episode_hash']==sha(row['episode_id'].encode())
    assert proto['model']==live['model']==iv.MODEL and proto['provider']=='apiyi' and proto['action_budget']==800
    assert proto['dataset_hashes']=={k+'.json':v for k,v in info['dataset_sha256'].items()}
    assert read(t/'activated.json')['installed'] and read(t/'start_private.json')['empty_map_and_memory']
    if read(folder(n)/'started.json')['retry']:assert (t/'restored.ok').exists()
    evidence={name:digest(t/(name+'.json')) for name in ('executed_actions_private','official_episode_private','actual_feedback_private','decision_evidence_private','protocol_private','finished','start_live','start_private','activated')}
    ep=read(t/'official_episode_private.json');actions=read(t/'executed_actions_private.json')
    assert len(actions)==read(t/'finished.json')['actions'] and actions==[r['action'] for r in ep['paper']['steps']]
    assert ep['episode_id']==row['episode_id'] and ep['required_target_count']==row['quota']
    m=summarize(ep)
    assert m['end']!='early_finish', 'outside ManyON termination set'
    assert m['steps']==sum(m[k] for k in ('forward','turn_left','turn_right','look_up','look_down','reports','finish'))
    assert approved_bundles()[str(n)]==info['policy_bundle']
    m['reports']=ep['target_report_count']
    m['tp']=ep['true_positive_count']
    m['fp']=ep['false_positive_count']
    m['duplicate_only']=ep['repeat_report_count']
    assert m['reports']==len(ep['report_events'])==ep['stop_count']
    reports=[{k:e[k] for k in ('step','near_targets','new_targets')} for e in ep['report_events']]
    assert evidence=={name:digest(t/(name+'.json')) for name in evidence}
    result=dict(ordinal=n,episode=row['episode_id'],condition=row['condition'],metrics=m,
        source='live_evaluation',supplement=extra(ep),recorded=dict(steps=len(actions),reports=reports),
        evidence=evidence,policy=info['policy_bundle'],diagnostics=diagnostics(t,n),protocol=info['protocol'])
    if m['tp']*2<m['quota']:
        result['oom_observed']=has_oom(audit_logs(t))
    return result

def has_oom(health):
    return any(entry.get('gpu_oom',0)>0 for logs in health.get('logs',{}).values() for entry in logs.values())

if __name__=='__main__':
    n=int(sys.argv[1])
    dest=C/'verified'/f'{n:03}.json'
    dest.parent.mkdir(exist_ok=True)
    assert not dest.exists()
    publish(dest,encoded(record(n)))
    try:
        import compare
        compare.update()
    except Exception:
        import traceback
        traceback.print_exc()

