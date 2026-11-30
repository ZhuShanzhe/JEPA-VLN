"""Replay archived native report inputs. Read official events only after gate assessment."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import cv2

from cross_view import CrossViewClaimGate
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'report_reverify_20261130c'))
from replay import NATIVE,ADAPTED,RT,PANEL,Frames,read


def episode(receipt):
    ref=read(receipt)
    p=Path(ref['result']); payload=p.read_bytes()
    assert hashlib.sha256(payload).hexdigest()==ref['result_sha256']
    ep,=json.loads(payload)['episodes']
    tr=ep['paper']['agent_trace']
    client=Frames(RT/'runs'/ref['evidence']['server_run']/'mapping/diagnostics'/(ep['episode_id']+'_frames'))
    a=SimpleNamespace(_instance_goal_index={},_paper_decisions=[],output_dir=str(p.parent/'agent'),client=client,
                      instance_store=SimpleNamespace(observations={},nodes=[]))
    ds=tr['decisions']
    gates=[CrossViewClaimGate(),CrossViewClaimGate()]
    rows=[]
    for c in tr['final_memory']['report_claims']:
        t=c['step']; iid=c['instance_id']; obs=SimpleNamespace(step_count=t,episode_id=ep['episode_id'])
        a._paper_decisions=[d for d in ds if d['step']<=t]
        d=next((d for d in a._paper_decisions[::-1] if d['step']==t),{})
        a.instance_store.observations={o['observation_id']:o for o in tr['observations'] if o['step']<=t}
        nodes=(d.get('agent_snapshot') or {}).get('instances',[])
        a.instance_store.nodes=[SimpleNamespace(iid=n['instance_id'],observation_ids=n['observation_ids']) for n in nodes]
        a._instance_goal_index.update({n['instance_id']:n.get('goal_index') for n in nodes})
        node=SimpleNamespace(iid=iid,observation_ids=c['observation_ids'])
        row=dict(step=t)
        for k,g in enumerate(gates):
            verdict=g.assess(a,obs,node)
            row[['shadow','sequential'][k]]=verdict
            if k==0 or verdict['decision']=='allow':
                g.record_sent(a,obs,node)
        rows.append(row)
    assert [r['step'] for r in rows]==[r['step'] for r in ep['report_events']]
    for row,ev in zip(rows,ep['report_events']):
        row.update(new=ev['new_targets'],near=ev['near_targets'],fp=ev['is_false_positive'])
    return dict(eid=ep['episode_id'],quota=ep['required_target_count'],rows=rows)


def aggregate(cases):
    keys='episodes episodes_with_report reports credited_new credited_no_new disjoint_evidence_passed disjoint_evidence_credited shadow_held shadow_new_held shadow_no_new_held sequential_held sequential_new_held sequential_no_new_held unique_lost_without_retry'
    m=Counter(dict.fromkeys(keys.split(),0))
    for c in cases:
        m['episodes']+=1;m['episodes_with_report']+=bool(c['rows'])
        for r in c['rows']:
            m['reports']+=1;m['credited_new']+=bool(r['new']);m['credited_no_new']+=not r['new']
            if r['shadow']['reason']=='distinct_in_shared_exposure':
                m['disjoint_evidence_passed']+=1
                m['disjoint_evidence_credited']+=bool(r['new'])
            for arm in ('shadow','sequential'):
                if r[arm]['decision']=='reobserve':
                    m[arm+'_held']+=1;m[arm+'_new_held']+=bool(r['new']);m[arm+'_no_new_held']+=not r['new']
        orig={i for r in c['rows'] for i in r['near']}
        kept={i for r in c['rows'] if r['sequential']['decision']=='allow' for i in r['near']}
        m['unique_lost_without_retry']+=len(orig-kept)
    return dict(m)


def main():
    cv2.setNumThreads(1)
    panel={r['episode_id']:r['ordinal'] for r in read(PANEL)['rows']}
    groups={'live_pair':list(sorted((RT/'pilots/opening_verify_first2_20261130c/comparison/accepted/second').glob('*.json'))),
            'native_development':[p for p in sorted(NATIVE.glob('*.json')) if p.stem in panel],
            'historical_adapted':sorted(ADAPTED.glob('*.json')),
            'native_reused_holdout':[p for p in sorted(NATIVE.glob('*.json')) if p.stem not in panel]}
    summary={}
    for g,paths in groups.items():
        cs=[episode(path) for path in paths]
        (HERE/('private_'+g+'.json')).write_text(json.dumps(cs))
        summary[g]=aggregate(cs)
        print(g,summary[g],flush=True)
        if g=='live_pair':
            print('live opportunities',[(panel[c['eid']],[(r['step'],r['shadow']) for r in c['rows']]) for c in cs],flush=True)
    (HERE/'summary.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
