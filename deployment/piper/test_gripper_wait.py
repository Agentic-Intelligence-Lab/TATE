"""Offline tests for gripper dwell timing, transition detection and cancellation."""
import time
import unittest
import numpy as np
from unittest.mock import Mock,patch
from gripper_wait import GripperWait
from cartesian_execution import execute_target
from recovery import TargetRejected


class GripperWaitTests(unittest.TestCase):
    def setUp(self):
        self.now=100.
        self.hardware=Mock()
        self.hardware.observe.return_value=[0]*8  # Open gripper.
        self.emit=Mock()
        self.wait=GripperWait(self.hardware,True,self.emit)
        self.patches=[patch('gripper_wait.time.monotonic',lambda:self.now),
                      patch('gripper_wait.time.sleep',self.sleep)]
        for p in self.patches:p.start();self.addCleanup(p.stop)

    def sleep(self,seconds):self.now+=seconds

    def send(self,width,active=lambda:True):
        return self.wait.send({'gripper_m':width},active)

    def test_open_close_edges_wait_but_repeated_commands_do_not(self):
        self.assertTrue(self.send(.1));self.assertEqual(self.now,100.)
        self.assertTrue(self.send(0));self.assertAlmostEqual(self.now,100.5)
        self.assertTrue(self.send(0));self.assertAlmostEqual(self.now,100.5)
        self.assertTrue(self.send(.1));self.assertAlmostEqual(self.now,101.)
        self.assertEqual(self.hardware.send_gripper.call_count,4)

    def test_initial_closed_feedback_does_not_wait_for_same_command(self):
        self.hardware.observe.return_value=[0]*7+[1]
        self.assertTrue(self.send(0));self.assertEqual(self.now,100.)

    def test_disabled_has_no_extra_observation_or_delay(self):
        self.wait.enabled=False
        self.assertTrue(self.send(0));self.assertEqual(self.now,100.)
        self.hardware.observe.assert_not_called()

    def test_bimanual_changes_share_one_dwell(self):
        self.hardware.observe.return_value=[0]*16
        self.assertTrue(self.send({'left':0,'right':0}));self.assertAlmostEqual(self.now,100.5)
        self.assertTrue(self.send({'left':0,'right':0}));self.assertAlmostEqual(self.now,100.5)
        self.assertTrue(self.send({'left':.1,'right':0}));self.assertAlmostEqual(self.now,101.)

    def test_stop_or_pause_interrupts_without_next_command(self):
        self.assertFalse(self.send(0,lambda:self.now<100.08))
        self.assertLess(self.now,100.1)
        self.hardware.send_gripper.assert_called_once()
        self.assertEqual(self.emit.call_args.kwargs['phase'],'interrupted')

    def test_feedback_fault_aborts_dwell(self):
        self.hardware.observe.side_effect=[[0]*8,RuntimeError('stale feedback')]
        with self.assertRaisesRegex(RuntimeError,'stale feedback'):self.send(0)

    def test_failed_gripper_command_does_not_start_dwell(self):
        self.hardware.send_gripper.side_effect=TargetRejected('0x04')
        with self.assertRaises(TargetRejected):self.send(0)
        self.emit.assert_not_called();self.assertEqual(self.now,100.)

    def test_rejected_cartesian_target_never_triggers_gripper(self):
        self.hardware.last_feedback_time=time.time()+10
        self.hardware.last_status_code=4
        target={'eef':[0]*8,'cartesian_sdk':[0]*6,'gripper_m':0}
        config={'limits':{'tracking_timeout_s':2,'target_rejection_settle_s':.15}}
        with self.assertRaises(TargetRejected):
            execute_target(self.hardware,target,config,lambda:True,self.emit,Mock(),
                           streaming=True,allow_rejection=True,gripper_wait=self.wait)
        self.hardware.send_gripper.assert_not_called()

    def test_successful_target_uses_dwell_before_returning(self):
        pose=[0,0,0,0,0,0,1,0]
        self.hardware.observe.return_value=np.asarray(pose)
        self.hardware.last_feedback_time=time.time()+10
        self.hardware.last_status_code=0
        target={'eef':pose,'cartesian_sdk':[0]*6,'gripper_m':0}
        config={'limits':{'tracking_timeout_s':2}}
        self.assertTrue(execute_target(self.hardware,target,config,lambda:True,self.emit,Mock(),
                                      streaming=True,gripper_wait=self.wait))
        self.assertAlmostEqual(self.now,100.5)
        self.hardware.send.assert_called_once_with(target)

if __name__=='__main__':unittest.main()
