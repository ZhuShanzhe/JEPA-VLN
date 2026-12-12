import unittest
from types import SimpleNamespace as B
from goal_contract import contract,vote_label,duplicate_only
from evidence_vote import evidence_vote

class Tests(unittest.TestCase):
    def setUp(self):
        self.goal='Find exactly two posters that are in color and depict mountains.'
        self.a=dict(physical_type='poster',task_label='color mountain poster',confidence='medium',support='mounted',exact_match=True,
           distinct_object_visible=True,unit_role='attached_object',boundary='own_perimeter',boundary_evidence='edges visible')
        self.b=dict(self.a,same_instance=True,resolves_support=True)
        self.stats=dict(native_mask_accepted=True,native_binding=True,source_verified=True,live_gate=True,current_support=76,
           extra_support=51,camera_gap_m=.3,source_gap_m=.4)
    def test_retain_modifiers(self):
        self.assertEqual(contract('Find 3 signs that show cities.'),('city sign',False))
        self.assertEqual(contract('Locate two jackets that are red!'),('red jacket',False))
        self.assertEqual(contract(self.goal),('color mountain poster',False))
        self.assertEqual(contract(self.goal,'Other_Model'),('other model',True))
        self.assertEqual(contract('Find two distinct lamp objects.'),('lamp',True))
        for extra in (' that are not red',' that are red or blue',' that are above desks',
                      ' behind doors',' that are in color and',' that are blue with yellow trim'):
            self.assertFalse(contract('Find two signs'+extra)[0])
    def test_same_gate_only(self):
        label=vote_label(self.goal,None,self.a,self.b)
        self.assertEqual(evidence_vote(self.a,self.b,label,self.stats),'joint_confirmation')
        for field,val in [('source_verified',False),('camera_gap_m',.14),('extra_support',15),('live_gate',False)]:
            self.assertNotEqual(evidence_vote(self.a,self.b,label,dict(self.stats,**{field:val})),'joint_confirmation')
        for field,val in [('task_label','poster'),('confidence','low'),('same_instance',False),
                          ('exact_match',False),('resolves_support',False),('unit_role','integral_surface')]:
            b=dict(self.b,**{field:val})
            self.assertNotEqual(evidence_vote(self.a,b,vote_label(self.goal,None,self.a,b),self.stats),'joint_confirmation')
    def test_repeated_observation_is_not_always_new_progress(self):
        agent=B(_p_notice=((8,False,(5,6)),),_p_crossed=0,_instance_plan_failures={8:dict(last_step=4)},
                instance_plan_retry_steps=40)
        new=((8,False,(5,6,7)),)
        self.assertTrue(duplicate_only(agent,new,0,9))
        for sig,x,step in [(new,1,9),(new,0,44),(((8,True,()),),0,9),
          (((8,False,(7,)),),0,9),(new+((12,False,(9,)),),0,9)]:
            self.assertFalse(duplicate_only(agent,sig,x,step))
        agent.target_instance_id=8
        self.assertFalse(duplicate_only(agent,new,0,9))
if __name__=='__main__':unittest.main()
