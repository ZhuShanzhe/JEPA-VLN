from unittest import TestCase,main
from unittest.mock import Mock
from types import SimpleNamespace as Box
from route_owner import tick

class Transition(TestCase):
    def setUp(self):
        self.obs=Box(step_count=6)
        self.old=Box(anchor_frame=1,dead_reckon=Mock())
        self.agent=Box(_route_state=Mock(),_route_action=Mock(return_value=2),_route_log=Mock(),
            _explore_follower=self.old,_explore_recovery_stage=0,_route_return=False,
            _adjusting=False,follower=None,_choose_high_level_target=Mock(return_value=3))
        self.fallback=Mock(return_value=1)

    def test_removed_or_replaced(self):
        for replacement in (None,Box(anchor_frame=1,dead_reckon=Mock())):
            self.agent._explore_follower=self.old
            def change(obs,slot):
                self.agent._explore_follower=replacement
                return 2
            self.agent._route_action.side_effect=change
            self.assertEqual(tick(self.agent,self.obs,self.fallback),2)
            self.assertIs(self.agent._explore_follower,replacement)
            self.old.dead_reckon.assert_not_called()
            if replacement:
                replacement.dead_reckon.assert_not_called()
            self.fallback.assert_not_called()

    def test_owned(self):
        self.assertEqual(tick(self.agent,self.obs,self.fallback),2)
        self.old.dead_reckon.assert_called_once_with(2)

    def test_cannot_update_twice(self):
        self.agent.follower=self.old
        tick(self.agent,self.obs,self.fallback)
        self.old.dead_reckon.assert_not_called()
        self.agent.follower=None
        self.agent._adjusting=True
        tick(self.agent,self.obs,self.fallback)
        self.old.dead_reckon.assert_not_called()

    def test_fallback_and_return(self):
        self.agent._route_action.return_value=None
        self.assertEqual(tick(self.agent,self.obs,self.fallback),1)
        self.agent._route_return=True
        self.assertEqual(tick(self.agent,self.obs,self.fallback),3)
        self.assertFalse(self.agent._route_return)
        self.old.dead_reckon.assert_not_called()

    def test_recovery_and_no_owner(self):
        self.agent._explore_recovery_stage=1
        self.assertEqual(tick(self.agent,self.obs,self.fallback),1)
        self.agent._explore_follower=None
        self.agent._explore_recovery_stage=0
        self.assertEqual(tick(self.agent,self.obs,self.fallback),1)
        self.agent._route_action.assert_not_called()

if __name__=='__main__':
    main()
