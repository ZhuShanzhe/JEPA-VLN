"""No network. Exercise queue ordering using real instance storage and stubbed evidence."""
from pathlib import Path
from types import SimpleNamespace as NS
import os
import sys
import unittest
import identity_guard as guard

if os.getenv('NAV_ROOT'):
    sys.path.insert(0,str(Path(os.environ['NAV_ROOT'])/'private_sources/MOST-Nav/agents'))
from instance_store import InstanceMemory


class Base:
    def _identity(self,obs,job):return [x['instance_id'] for x in job['neighbors']]
    def _owned(self,oid):return True
    def _metric_scale_value(self):return 1.0
    def _route_log(self,obs,event,**kw):self.events.append(event)
    def _hold_identity(self,oid,reason,fields):return {'error':reason}
    def _tool_resolve_duplicate(self,oid,decision,other=None,text=''):
        row=self.instance_store.get_observation(oid)
        if decision=='NEW':node=self.instance_store.create_instance(row)
        else:
            node=self.instance_store.get(other)
            self.instance_store.attach_observation(node,row)
        self._dup_ledger.pop(oid)
        return dict(instance_id=node.iid)
    def _tool_merge_instances(self,keep,drop,text=''):
        self.instance_store.merge_instances(keep,drop)
        return dict(merged=drop,into=keep)
    def _review_pair(self,obs,job,oid,iid):pass
    def _compare(self,oid,iid):return dict(relation=self.answers.get((oid,iid),'unknown'))
    def _sol_pair_review(self,oid,iid):
        return dict(relation=self.answers.get((oid,iid),'unknown'),new_evidence='object',
                    old_evidence='object',new_part_bound=True)
    def _stamp_pending_outcome(self,*args):pass
    def _report_found(self,iid):
        return 6 if self.instance_store.claim(self.instance_store.get(iid),5) else 2


class Fixture(guard.IdentityGuard,Base):
    def __init__(self):
        self.instance_store=InstanceMemory()
        self.target_instance_id=None
        self.instance_dup_radius_m=2.
        self._instance_goal_index={}
        self._last_observation=NS(goal_text='objects',episode_id='test')
        self._dup_ledger={}
        self._inbox={}
        self.answers={}
        self.events=[]
        self.geometry=True
        self._ig_init()
    def _ig_overlap(self,oid,node):return self.geometry
    def add(self,x,f,create=True):
        s=self.instance_store
        r=s.new_observation([x,0,0],frame_id=f,candidate_id='o'+str(len(s.observations)))
        if not create:return r
        n=s.create_instance(r)
        self._inbox[n.iid]=True
        return n
    def pair(self,a,b,label):
        for x,y in ((a,b),(b,a)):
            for oid in x.observation_ids:self.answers[oid,y.iid]=label


class Cases(unittest.TestCase):
    def setUp(self):
        self.m=Fixture()
        self.a=self.m.add(.0,1)
        self.b=self.m.add(.1,2)
        self.obs=self.m._last_observation
    def test_refresh(self):
        m=self.m
        row=m.add(.08,3,False)
        m._dup_ledger[row.oid]=dict(neighbors=[dict(instance_id=self.a.iid)])
        m.answers[row.oid,self.a.iid]='distinct'
        self.assertEqual(m._identity(self.obs,dict(oid=row.oid)),[1,2])
        self.assertIn('error',m._tool_resolve_duplicate(row.oid,'NEW'))
        m.answers[row.oid,self.b.iid]='same'
        self.assertEqual(m._tool_resolve_duplicate(row.oid,'DUPLICATE',2)['instance_id'],2)
        self.assertEqual(len(m.instance_store.nodes),2)
    def test_multiple_same(self):
        m=self.m
        c=m.add(.06,3,False)
        m._dup_ledger[c.oid]=dict(neighbors=[dict(instance_id=i)for i in [1,2]])
        m.pair(self.a,self.b,'same')
        for i in [1,2]:m.answers[c.oid,i]='same'
        m._ig_reconcile(self.obs,c.oid,[1,2])
        self.assertEqual(len(m.instance_store.nodes),1)
        self.assertEqual(m._ig_refresh(self.obs,c.oid),[1])
        self.assertEqual(m._ig_id(2),1)
        self.assertNotIn(2,m._inbox)
    def test_protect_report(self):
        m=self.m
        m.pair(self.a,self.b,'same')
        self.assertEqual(m._report_found(1),6)
        self.assertNotEqual(m._report_found(2),6)
        self.assertEqual(len(m.instance_store.report_claims),1)
        self.assertFalse(m._inbox)
    def test_separate_neighbors(self):
        m=self.m
        m.pair(self.a,self.b,'distinct')
        self.assertEqual([m._report_found(i)for i in (1,2)],[6,6])
    def test_distance_alone_not_enough(self):
        m=self.m
        m.geometry=False
        m.pair(self.a,self.b,'same')
        self.assertFalse(m._ig_direct(self.obs,self.a,self.b))
    def test_different_masks_in_same_frame(self):
        m=self.m
        n=m.add(.05,1)
        m.pair(self.a,n,'same')
        self.assertFalse(m._ig_direct(self.obs,self.a,n))
    def test_pending_cannot_auto_merge(self):
        self.assertFalse(self.m._ig_direct(self.obs,self.a,self.b))
    def test_distinct_goals(self):
        m=self.m
        m._instance_goal_index={1:1,2:2}
        m.pair(self.a,self.b,'same')
        self.assertFalse(m._ig_direct(self.obs,self.a,self.b))
    def test_past_reports_immutable(self):
        m=self.m
        m.pair(self.a,self.b,'distinct')
        self.assertEqual([m._report_found(i)for i in [1,2]],[6,6])
        self.assertIn('error',m._tool_merge_instances(1,2))
        self.assertEqual(len(m.instance_store.report_claims),2)


if __name__=='__main__':unittest.main()
