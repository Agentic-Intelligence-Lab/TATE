"""Feedback pacing tests: direct model targets, no interpolation or hardware."""
import time
import unittest
from unittest.mock import Mock,patch
import numpy as np
from common import read_config
from eef import pose_vector,decode_target
from cartesian_execution import execute_target
from common import CANONICAL_LEFT

class Clock:
    def __init__(self):self.now=100.
    def monotonic(self):return self.now
    def sleep(self,t):self.now+=t

class GovernorTests(unittest.TestCase):
    def setUp(self):
        self.config=read_config();self.current=pose_vector([.25,.1,.22,0,0,0],.1,self.config)
        self.governor=dict(self.config['tracking_governor'],fps=30)
    def execute(self,distance,feedback=None,active=None):
        clock=Clock();h=Mock();h.last_status_code=0;h.last_feedback_time=time.time()+10
        goal=self.current.copy();goal[0]+=distance
        target=decode_target(np.r_[CANONICAL_LEFT,goal],self.current,self.config,.8)
        h.observe.side_effect=lambda **_:feedback(clock,goal) if feedback else self.current.copy()
        with patch('cartesian_execution.time.monotonic',clock.monotonic),patch('cartesian_execution.time.sleep',clock.sleep):
            result=execute_target(h,target,self.config,lambda:active(clock) if active else True,Mock(),Mock(),
                                  streaming=True,allow_rejection=True,governor=self.governor)
        h.send.assert_called_once_with(target)
        return clock.now-100,result,h,target
    def test_small_error_keeps_nominal_pacing_and_original_target(self):
        elapsed,result,h,target=self.execute(.005)
        self.assertTrue(result);self.assertGreaterEqual(elapsed,1/30-.000001)
        self.assertLess(elapsed,.05);h.send_gripper.assert_called_once_with(target)
    def test_moderate_lag_reduces_progression_rate(self):
        elapsed,result,_,_=self.execute(.025)
        self.assertTrue(result);self.assertGreaterEqual(elapsed,2/30-.000001)
    def test_large_goal_is_sent_once_and_waits_for_feedback_recovery(self):
        def feedback(clock,goal):return goal.copy() if clock.now>=100.2 else self.current.copy()
        elapsed,result,h,target=self.execute(.09,feedback)
        self.assertTrue(result);self.assertGreaterEqual(elapsed,.2-.000001)
        self.assertAlmostEqual(target['eef'][0],self.current[0]+.09)
    def test_stop_interrupts_wait_without_new_pose_commands(self):
        _,result,h,_=self.execute(.09,active=lambda clock:clock.now<100.05)
        self.assertFalse(result);self.assertEqual(h.send.call_count,1);h.send_gripper.assert_not_called()
    def test_persistent_large_error_stops_after_lag_timeout(self):
        with self.assertRaisesRegex(RuntimeError,'Tracking lag did not recover'):self.execute(.09)
    def test_smoothing_configuration_is_removed(self):
        self.assertNotIn('smoothing',self.config)
        self.assertTrue(self.config['tracking_governor']['enabled'])

if __name__=='__main__':unittest.main()
