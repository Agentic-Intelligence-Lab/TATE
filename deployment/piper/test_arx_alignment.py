import copy
import unittest
from unittest.mock import Mock,patch
import time
import numpy as np
from scipy.spatial.transform import Rotation
from common import read_config,CANONICAL_LEFT
from eef import pose_vector,decode_target
from cartesian_execution import execute_target
from recovery import TargetRejected

class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.config=read_config()
        self.current=pose_vector([.25,.1,.22,0,0,0],.1,self.config)
        self.goal=self.current.copy();self.goal[0]+=.1;self.goal[3:7]=Rotation.from_euler('z',90,degrees=True).as_quat()
        self.target=decode_target(np.r_[CANONICAL_LEFT,self.goal],self.current,self.config,.8)
    def test_arx_profile_accepts_100mm_90degree_change_within_workspace(self):
        self.assertIsNone(self.config['limits']['max_step_m']);self.assertIsNone(self.config['limits']['max_step_deg'])
        self.assertEqual(len(self.target['cartesian_sdk']),6)
        old=copy.deepcopy(self.config);old['limits'].update(max_step_m=.025,max_step_deg=12)
        with self.assertRaises(ValueError):decode_target(np.r_[CANONICAL_LEFT,self.goal],self.current,old,.8)
    def test_workspace_and_quaternion_checks_remain(self):
        for change in ('workspace','quaternion'):
            goal=self.goal.copy()
            if change=='workspace':goal[0]=2
            else:goal[3:7]=0
            with self.assertRaises(ValueError):decode_target(np.r_[CANONICAL_LEFT,goal],self.current,self.config,.8)
    def hardware(self):
        h=Mock();h.last_status_code=0;h.last_feedback_time=time.time()+10
        h.observe.return_value=self.current
        return h
    def test_streaming_does_not_wait_for_far_target_to_arrive(self):
        h=self.hardware();emit=Mock();on_send=Mock()
        with patch('cartesian_execution.time.sleep',side_effect=AssertionError('Must not wait for arrival')):
            self.assertTrue(execute_target(h,self.target,self.config,lambda:True,emit,on_send,streaming=True,allow_rejection=True))
        h.send.assert_called_once();h.send_gripper.assert_called_once();on_send.assert_called_once()
        self.assertEqual(emit.call_args.kwargs['execution_mode'],'streaming')
        self.assertGreater(emit.call_args.kwargs['position_error_m'],.025)
    def test_reference_restore_still_requires_arrival(self):
        config=copy.deepcopy(self.config);config['limits']['tracking_timeout_s']=0
        h=self.hardware()
        with self.assertRaisesRegex(RuntimeError,'tracking timeout'):
            execute_target(h,self.target,config,lambda:True,Mock(),Mock(),streaming=False)
        h.send_gripper.assert_not_called()
    def test_streaming_stop_and_fault_are_not_ignored(self):
        h=self.hardware()
        self.assertFalse(execute_target(h,self.target,self.config,lambda:False,Mock(),Mock(),streaming=True))
        h.send.assert_not_called()
        h.observe.side_effect=RuntimeError('collision')
        with self.assertRaisesRegex(RuntimeError,'collision'):
            execute_target(h,self.target,self.config,lambda:True,Mock(),Mock(),streaming=True)
        h.send_gripper.assert_not_called()
    def test_rejected_stream_target_does_not_command_gripper(self):
        h=self.hardware();h.last_status_code=4
        config=copy.deepcopy(self.config);config['limits']['target_rejection_settle_s']=0
        with self.assertRaises(TargetRejected):
            execute_target(h,self.target,config,lambda:True,Mock(),Mock(),streaming=True,allow_rejection=True)
        h.send_gripper.assert_not_called()

if __name__=='__main__':unittest.main()
