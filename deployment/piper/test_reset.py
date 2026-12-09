"""Reset UI/process and motion-core tests using mocked arms only."""
from pathlib import Path
import json
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock,patch
import reset_right
import server

class ResetTests(unittest.TestCase):
    def arm(self):
        a=Mock()
        a.GetArmLowSpdInfoMsgs.return_value=NS(**{f'motor_{i}':NS(foc_status=NS(driver_enable_status=True)) for i in range(1,7)})
        return a

    def test_zero_reaches_feedback_and_never_commands_gripper(self):
        arm=self.arm();events=Mock()
        readings=[([10000]*6,0),([5000]*6,0)]+[([0]*6,0)]*10
        with patch.object(reset_right,'read_arm',side_effect=readings),patch.object(reset_right.time,'sleep'):
            reset_right.return_zero(arm,lambda:None,events)
        self.assertEqual(events.call_args.args[0],'reset_done')
        self.assertEqual(events.call_args.kwargs['max_error_deg'],0)
        arm.GripperCtrl.assert_not_called()
        self.assertTrue(all(c.args==(0,0,0,0,0,0) for c in arm.JointCtrl.call_args_list))
        self.assertTrue(all(5<=c.args[2]<=10 for c in arm.MotionCtrl_2.call_args_list))

    def test_speed_stays_ten_until_terminal_segment_and_finishes_at_five(self):
        self.assertEqual(reset_right.zero_speed(100000,100000),10)
        self.assertEqual(reset_right.zero_speed(20000,100000),10)
        self.assertEqual(reset_right.zero_speed(10000,100000),10)
        self.assertEqual(reset_right.zero_speed(5000,100000),8)
        self.assertEqual(reset_right.zero_speed(0,100000),5)
        self.assertTrue(all(5<=reset_right.zero_speed(v,100000)<=10 for v in range(100001)))

    def test_stop_during_motion_holds_measured_joints(self):
        arm=self.arm()
        def check():
            if arm.JointCtrl.called:raise reset_right.ResetCancelled('stop')
        with patch.object(reset_right,'read_arm',return_value=([10000]*6,0)),patch.object(reset_right.time,'sleep'):
            with self.assertRaises(reset_right.ResetCancelled):reset_right.return_zero(arm,check,Mock())
        self.assertEqual(arm.JointCtrl.call_args_list[0].args,(0,)*6)
        self.assertEqual(arm.JointCtrl.call_args_list[-1].args,(10000,)*6)
        arm.GripperCtrl.assert_not_called()

    def test_cancel_before_motion_sends_no_commands(self):
        arm=self.arm()
        with self.assertRaises(reset_right.ResetCancelled):
            reset_right.return_zero(arm,Mock(side_effect=reset_right.ResetCancelled()),Mock())
        arm.EnableArm.assert_not_called();arm.JointCtrl.assert_not_called()

    def test_reset_is_blocked_until_session_finishes_and_excludes_prepare(self):
        with tempfile.TemporaryDirectory() as d,patch.object(server,'ROOT',Path(d)), \
             patch.object(server,'read_config',return_value={'robot_python':'robot','model_python':'model'}):
            m=server.Manager();m.runner=Mock();m.runner.poll.return_value=None
            with patch.object(m,'spawn') as spawn:
                with self.assertRaisesRegex(ValueError,'Stop'):m.action('reset',{})
                spawn.assert_not_called()
            m.runner.poll.return_value=0
            reset=Mock();reset.poll.return_value=None
            with patch.object(m,'spawn',return_value=reset) as spawn:
                m.action('reset',{})
            self.addCleanup(m.log.close)
            self.assertEqual(spawn.call_args.args[0],['robot',str(Path(d)/'reset_right.py'),'--arm-mode','single'])
            self.assertEqual(spawn.call_args.args[1],'reset')
            with patch.object(server,'checkpoint_status',return_value={}):
                self.assertTrue(m.snapshot()['reset_active'])
            with self.assertRaises(ValueError):m.action('prepare',{})
            m.action('heartbeat',{});m.action('stop',{})
            sent=[json.loads(c.args[0])['action'] for c in reset.stdin.write.call_args_list]
            self.assertEqual(sent,['heartbeat','stop'])
            self.assertEqual(m.phase,'stopping')

    def test_monitor_preserves_reset_success(self):
        with tempfile.TemporaryDirectory() as d,patch.object(server,'ROOT',Path(d)),patch.object(server,'read_config',return_value={}):
            m=server.Manager();p=Mock()
            p.stdout=[json.dumps({'event':'reset_started','joint_deg':[10]*6}),
                      json.dumps({'event':'reset_done','joint_deg':[0]*6,'max_error_deg':0}),
                      json.dumps({'event':'closed'})]
            p.wait.return_value=0;m.monitor(p,'reset')
            self.assertEqual(m.phase,'idle');self.assertEqual(m.detail['event'],'reset_done')

if __name__=='__main__':unittest.main()
