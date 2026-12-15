"""Pre-report evidence comparison. No simulator position, target semantics, or scoring input."""
from copy import deepcopy
from math import hypot, isfinite, remainder

def _box(row):
    try:
        box=tuple(map(float,row['bbox']))
        if len(box)==4 and all(isfinite(x) for x in box) and 0<=box[0]<box[2]<=518 and 0<=box[1]<box[3]<=518:
            return box
    except (ValueError,KeyError,TypeError):
        pass
    return None

def _sources(observations):
    out=[]
    for o in observations:
        if o is None or o.get('frame_id') is None or o.get('step') is None:continue
        b=_box(o)
        if b:out.append(dict(frame=int(o['frame_id']),step=int(o['step']),box=b,oid=o.get('observation_id')))
    return out

def _pair(a,b):
    if a['frame']!=b['frame']:return None
    x,y=a['box'],b['box']
    sizes=[(q[2]-q[0])*(q[3]-q[1]) for q in (x,y)]
    cross=max(0,min(x[2],y[2])-max(x[0],y[0]))*max(0,min(x[3],y[3])-max(x[1],y[1]))
    if cross/(sum(sizes)-cross)>.88:return 'same'
    # A thin part nested in a much larger box cannot certify two individuals.
    if min(sizes)>=64 and cross/min(sizes)<.03 and min(min(q[2]-q[0],q[3]-q[1]) for q in (x,y))>=8:return 'distinct'
    return None

def _wide(s):
    l,t,r,b=s['box']
    return (l<=2 and r>=516) or (t<=2 and b>=516)

def _position(d):
    metric=(d.get('agent_snapshot') or {}).get('metric_transform') or {}
    anchor=(d.get('agent_snapshot') or {}).get('slam_anchor')
    pose=((d.get('world_state') or {}).get('navigation') or {}).get('current_pose') or {}
    try:
        scale=float(metric['scale']);v=[float(pose[k]) for k in ('x_m','y_m','yaw_deg')]
        if not anchor or not scale>0 or not all(isfinite(x) for x in (scale,*v)):return None
        return dict(x=v[0]/scale,y=v[1]/scale,scale=scale,yaw=v[2],anchor=tuple(anchor))
    except (KeyError,ValueError,TypeError):return None

def build_candidate(iid,step,goal,sources,decision,known=None):
    """One frozen native snapshot. The known table carries later *already registered* observations."""
    d=decision if decision and decision.get('step')==step else {}
    ws=d.get('world_state') or {}
    instance=next((r for r in ws.get('instances',[]) if r.get('id')==iid),{})
    ss=_sources(sources)
    conflicts=ws.get('rejected_spots') or []
    ambiguous=any(q['step']==r.get('step') and abs(q['frame']-r['frame_id'])<=1 and
                  ('does not show' in str(r.get('reason','')).lower() or 'not a' in str(r.get('reason','')).lower())
                  for q in ss for r in conflicts if r.get('frame_id') is not None)
    return dict(iid=iid,step=int(step),goal=goal,sources=ss,pose=_position(d),
                nearby={n['id']:n['dist_m'] for n in instance.get('nearby',[]) if n.get('reported')},
                competing_source=ambiguous,known={k:_sources(v) for k,v in (known or {}).items()})

def candidate_from_native(agent,obs,node):
    step=int(obs.step_count)
    dec=next((d for d in reversed(getattr(agent,'_paper_decisions',())) if d.get('step')==step),None)
    def records(n):
        recs=[agent.instance_store.observations.get(i) for i in n.observation_ids]
        return [r.as_dict() for r in recs if r is not None and r.step<=step]
    known={n.iid:records(n) for n in agent.instance_store.nodes if n.reported}
    return build_candidate(node.iid,step,getattr(agent,'_instance_goal_index',{}).get(node.iid),records(node),dec,known)

def _reply(decision,reason,ref=None):
    return dict(decision=decision,reason=reason,reference=ref)

class ClaimIdentityGate:
    def __init__(self):
        self.sent=[]
        self.station=0
        self.pending={}
    def note_action(self,actual_action):
        # Attempted translation invalidates same-station certainty, including at collisions.
        if actual_action not in (0,2,3,4,5,6):self.station+=1
    def assess(self,candidate):
        c=candidate;ss=c['sources']
        old=[p for p in self.sent if p['goal']==c['goal']]
        verdict=None
        for p in old:
            if p['iid']==c['iid']:
                return _reply('duplicate','canonical_id_previously_sent',p['iid'])
            previous=c['known'].get(p['iid']) or p['sources']
            evidence={_pair(a,b) for a in ss for b in previous}
            if 'distinct' in evidence and 'same' in evidence:
                verdict=_reply('reobserve','contradictory_registered_boxes',p['iid']);break
            if 'same' in evidence:
                return _reply('duplicate','same_frame_same_registered_box',p['iid'])
            if 'distinct' in evidence:continue
            if p['station']==self.station:
                verdict=_reply('reobserve','same_station_without_distinct_covisibility',p['iid']);break
            if len(ss)!=1:continue
            a=ss[0];pose=c['pose'];old_pose=p['pose']
            # One old source whose existence predates a previous report cannot distinguish it
            # from that report if the latter's only evidence spans the entire image.
            if a['step']<p['step'] and len(previous)==1 and _wide(previous[0]):
                verdict=_reply('reobserve','stale_singleton_after_unlocalized_reference',p['iid']);break
            if not (_wide(a) and c['competing_source'] and c['nearby'].get(p['iid'],float('inf'))<=2.0 and pose and old_pose and pose['anchor']==old_pose['anchor']):continue
            dist=hypot(pose['x']-old_pose['x'],pose['y']-old_pose['y'])*pose['scale']
            yaw=abs(remainder(pose['yaw']-old_pose['yaw'],360))
            if dist<=.75 and 15<=yaw<=150:
                verdict=_reply('reobserve','ambiguous_singleton_on_return_to_prior_site',p['iid']);break
        key=(c['goal'],c['iid'])
        signature=frozenset((r['frame'],r['box']) for r in ss)
        if verdict:
            self.pending.setdefault(key,(signature,verdict))
            return verdict
        if key in self.pending:
            old_sig,hint=self.pending[key]
            # Movement or a new frame number for an old image is not validation. A
            # second independent registered view or current-frame separated pair is needed.
            now={f for f,b in signature};then={f for f,b in old_sig}
            p=next((p for p in old if p['iid']==hint['reference']),None)
            previous=c['known'].get(p['iid']) or p['sources'] if p else []
            distinct=any(_pair(a,b)=='distinct' for a in ss for b in previous)
            if not distinct and not (len(now)>=2 and now-then and any(not _wide(a) and a['frame'] not in then for a in ss)):
                return _reply('reobserve','awaiting_independent_registered_evidence',hint['reference'])
            return _reply('allow','refreshed_native_instance_evidence',hint['reference'])
        return _reply('allow','native_candidate_without_unresolved_identity_conflict')
    def record_sent(self,candidate):
        # This list describes actions that were actually emitted. It is never a GT count.
        self.sent.append(dict(iid=candidate['iid'],step=candidate['step'],goal=candidate['goal'],
                              sources=deepcopy(candidate['sources']),station=self.station,pose=deepcopy(candidate['pose'])))
        self.pending.pop((candidate['goal'],candidate['iid']),None)
