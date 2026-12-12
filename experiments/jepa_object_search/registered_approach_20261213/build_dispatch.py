"""Bind registered targets to the current frame before yielding to an old relook."""
import ast,json,os
from build_guard import digest, once, HERE
from build_handoff import DEST as PARENT

def location(tag):
    assert tag.isalnum()
    return HERE.parent/f'sol_registered_dispatch_{tag}_20261212'

def integrate(src):
    src=once(src,"            if not info:continue\n            ready,source,cid,view,why=info", """            if not info:
                if slot['at']==step:
                    self._route_log(obs,'local_approach_deferred',instance=iid,reason='no_consistent_anchor')
                continue
            ready,source,cid,view,why=info""")
    src=once(src,"            if cross_boundary and not can_enter_local_range(self,obs,info):continue",
             """            if cross_boundary and not can_enter_local_range(self,obs,info):
                if slot['at']==step:
                    self._route_log(obs,'local_approach_deferred',instance=iid,reason='outside_safe_entry',
                        horizontal=float(view[2]),yaw=float(view[0]),tilt=float(view[1]),source=source)
                continue""")
    src=once(src,"                    and (self._active_review or iid in self._instance_plan_failures)):continue",
             """                    and (self._active_review or iid in self._instance_plan_failures)):
                # The capture timestamp and the native identity commit are different clocks.
                # An in-flight verification can be superseded only by a new, corroborated
                # local leg with live clearance, never by old network replies alone.
                if not (cross_boundary and slot['at']==step and not slot['attempts']
                        and len(slot.get('rev',()))>=2 and has_support(self,iid,cid)):
                    continue""")
    src=once(src,"class InstancePriority:",'''def has_support(agent,iid,cid):
    ref=agent._metric_instance_anchors.get(cid)
    node=agent.instance_store.get(iid)
    if ref is None or node is None or node.reported:return False
    for row in agent._metric_node_observations(node):
        prior=agent._metric_instance_anchors.get(row.candidate_id)
        if prior is None or prior.component!=ref.component or prior.source_step>=ref.source_step:
            continue
        if np.linalg.norm(prior.point-ref.point)<=.32:return True
    return False

class InstancePriority:''')
    # Freeze the last controller's delayed resume when another one has just taken over.
    src=once(src,"        self._pause_review(obs)\n        self._pause_branch","""        self._pause_review(obs)
        self._pending_resume=False
        self._pause_branch""")
    # Do not clear the motion counter on a reported / failed move, nor
    # accidentally reassign a pending motion to the suspended lease.
    src=once(src,"            self._route_log(obs,'intent_queued',instance=iid,observations=len(rev))",
             """            self._route_log(obs,'intent_queued',instance=iid,observations=len(rev),
                current_frame=self._inbox[iid]['fresh'],active_review=bool(getattr(self,'_active_review',None)),
                active_approach=bool(self._approach),already_checked=step==self._done_tick,
                mode=getattr(self,'mode',None),has_target=getattr(self,'target_instance_id',None) is not None)""")
    return src

def build(tag):
    os.umask(0o077)
    dst=location(tag)
    dst.mkdir(exist_ok=True)
    source=PARENT/'approach_release.json'
    parent=json.loads(source.read_bytes())
    stamps={}
    def add(name,raw):
        p=dst/name
        assert p.resolve().is_relative_to(dst)
        p.parent.mkdir(exist_ok=True,parents=True)
        if name.endswith('.py'):ast.parse(raw)
        if not p.exists():
            with p.open('xb') as stream:stream.write(raw)
        assert p.read_bytes()==raw,name
        stamps[name]=digest(p)
    for name,want in parent['sha256'].items():
        src=PARENT/name
        assert src.resolve().is_relative_to(PARENT) and digest(src)==want,name
        data=src.read_bytes()
        if name=='instance_priority.py':
            data=integrate(data.decode())
            data=once(data,"            self._active_review=None\n        self._motion_charge",
                      """            self._active_review=None
            if hasattr(self,'_ae_current'):self._ae_current=None
        self._motion_charge""").encode()
        if name=='evidence_vote.py':
            data=once(data.decode(),"        vote=evidence_vote(res,other,task_name(obs.goal_text,cat),stats)",
                """        from goal_contract import vote_label
        label=vote_label(obs.goal_text,cat,res,other)
        vote=evidence_vote(res,other,label,stats)""").encode()
        if name=='progress_leg.py':
            data=once(data.decode(),"        if sig!=self._p_notice or crossed!=self._p_crossed:",
                """        if sig!=self._p_notice or crossed!=self._p_crossed:
            from goal_contract import duplicate_only
            if duplicate_only(self,sig,crossed,int(obs.step_count)):
                self._p_notice=sig
                self._route_log(obs,'repeat_evidence_kept_for_local_review',
                                quiet=int(obs.step_count)-self._p_signal)
                return""").encode()
        if name=='run_case.py':
            data=once(data.decode(),"        structured = agent.vlm.chat_json",
                      "        import route_owner\n        route_owner.install(agent)\n        structured = agent.vlm.chat_json").encode()
        add(name,data)
    for name in ('route_owner.py','goal_contract.py','test_contract.py'):
        add(name,(HERE/name).read_bytes())
    info=dict(parent, source=PARENT.name, source_hash=digest(source),sha256=stamps,
        policy_files=parent['policy_files']+['run_case.py','route_owner.py','progress_leg.py','evidence_vote.py','goal_contract.py'])
    for name in ['replay_physical.py','replay_entry.py','test_oblique.py','test_handoff.py','test_owner.py','test_dispatch.py']:
        add(name,(HERE/name).read_bytes())
    f=dst/'approach_release.json'
    if not f.exists():
        with f.open('x') as out:json.dump(info,out,indent=2)
    assert json.loads(f.read_bytes())==info
    print(len(stamps),'verified in',dst.name)
    return dst
if __name__=='__main__':
    import sys
    build(sys.argv[1])
