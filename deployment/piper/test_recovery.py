"""Offline rejection recovery: no real hardware, camera or policy model."""
import time
import unittest
from unittest.mock import Mock
from types import SimpleNamespace as NS
from common import read_config
from hardware import Hardware
from recovery import TargetRejected,RecoveryExhausted,RetryBudget,execute_chunk,prepare_candidate

class RecoveryTests(unittest.TestCase):
    def execute(self,actions,track,decode=lambda x:x,active=lambda:True,steps=1):
        self.events=[]
        return execute_chunk(actions,steps,decode,track,active,lambda begun:None,
                             lambda kind,**x:self.events.append((kind,x)))

    def test_controller_rejection_skips_to_next_and_counts_only_success(self):
        track=Mock(side_effect=[TargetRejected('0x04'),True])
        self.assertEqual(self.execute([1,2,3],track),1)
        self.assertEqual([x.args[0] for x in track.call_args_list],[1,2])
        self.assertEqual(self.events[0][1]['source'],'controller_0x04')

    def test_whole_chunk_is_searched_and_sixth_failed_chunk_stops(self):
        budget=RetryBudget(5);track=Mock(side_effect=TargetRejected('0x04'))
        for expected in range(1,6):
            self.assertEqual(budget.finish_chunk(self.execute(range(50),track)),expected)
        with self.assertRaises(RecoveryExhausted):
            budget.finish_chunk(self.execute(range(50),track))
        self.assertEqual(track.call_count,300) # original chunk + five reinferences

    def test_success_resets_budget(self):
        b=RetryBudget();self.assertEqual(b.finish_chunk(0),1)
        self.assertIsNone(b.finish_chunk(1));self.assertEqual(b.finish_chunk(0),1)

    def test_other_fault_and_timeout_abort_without_next_target(self):
        for fault in (RuntimeError('collision'),RuntimeError('stale feedback'),TimeoutError('tracking')):
            track=Mock(side_effect=fault)
            with self.assertRaises(type(fault)):self.execute([1,2,3],track)
            self.assertEqual(track.call_count,1)

    def test_guarded_candidate_is_not_sent(self):
        def decode(x):
            if x==1:raise ValueError('workspace')
            return x
        track=Mock(return_value=True)
        self.assertEqual(self.execute([1,2,3],track,decode=decode),1)
        track.assert_called_once_with(2)

    def test_pause_stop_interrupt_search(self):
        track=Mock(return_value=False)
        self.assertIsNone(self.execute([1,2,3],track));self.assertEqual(track.call_count,1)
        track.reset_mock();self.assertIsNone(self.execute([1,2],track,active=lambda:False))
        track.assert_not_called()

    def test_zero_retry_budget(self):
        with self.assertRaises(RecoveryExhausted):RetryBudget(0).finish_chunk(0)
        for x in (6,-1,True):
            with self.assertRaises(ValueError):RetryBudget(x)

    def test_prepare_skips_first_invalid_and_returns_later_candidate(self):
        infer=Mock(return_value=('measured',[1,2,3]));events=Mock()
        def decode(action,observed):
            self.assertEqual(observed,'measured')
            if action==1:raise ValueError('step limit')
            return {'target':action}
        self.assertEqual(prepare_candidate(infer,decode,lambda:True,events),
                         ('measured',1,{'target':2}))
        infer.assert_called_once();self.assertEqual(events.call_args.kwargs['phase'],'preparing')

    def test_prepare_has_exactly_five_additional_inferences(self):
        infer=Mock(return_value=('measured',range(50)))
        decode=Mock(side_effect=ValueError('too far'));events=Mock()
        with self.assertRaises(RecoveryExhausted):
            prepare_candidate(infer,decode,lambda:True,events,maximum=5)
        self.assertEqual(infer.call_count,6);self.assertEqual(decode.call_count,300)
        retries=[c.kwargs['attempt'] for c in events.call_args_list if c.args[0]=='reinference']
        self.assertEqual(retries,[1,2,3,4,5])

    def test_prepare_new_inference_uses_its_new_observation(self):
        infer=Mock(side_effect=[('old',[1]),('fresh',[2])])
        def decode(action,observed):
            if observed=='old':raise ValueError('too far')
            return action
        self.assertEqual(prepare_candidate(infer,decode,lambda:True,Mock()),('fresh',0,2))
        self.assertEqual(infer.call_count,2)

    def test_prepare_stop_and_non_guard_fault_do_not_retry(self):
        infer=Mock()
        self.assertIsNone(prepare_candidate(infer,Mock(),lambda:False,Mock()))
        infer.assert_not_called()
        active=Mock(side_effect=[True,True,False])
        infer.return_value=('measured',[1,2])
        decode=Mock()
        self.assertIsNone(prepare_candidate(infer,decode,active,Mock()))
        decode.assert_not_called()
        infer.reset_mock()
        with self.assertRaisesRegex(RuntimeError,'stale'):
            prepare_candidate(infer,Mock(side_effect=RuntimeError('stale')),lambda:True,Mock())
        infer.assert_called_once()

    def hardware(self,code):
        h=Hardware(read_config());now=time.time()
        h.rx={k:time.monotonic() for k in (0x2a1,0x2a2,0x2a3,0x2a4,0x2a8)}
        h.arm=Mock()
        h.arm.GetArmEndPoseMsgs.return_value=NS(time_stamp=now,Hz=200,end_pose=NS(
            X_axis=250000,Y_axis=0,Z_axis=220000,RX_axis=0,RY_axis=0,RZ_axis=0))
        h.arm.GetArmGripperMsgs.return_value=NS(time_stamp=now,Hz=200,gripper_state=NS(grippers_angle=100000))
        h.arm.GetArmStatus.return_value=NS(time_stamp=now,Hz=200,arm_status=NS(arm_status=code))
        return h

    def test_only_0x04_is_permitted_for_recovery_observation(self):
        h=self.hardware(4)
        with self.assertRaises(TargetRejected):h.observe()
        self.assertEqual(h.observe(allow_target_rejected=True).shape,(8,))
        self.assertEqual(h.last_status_code,4)
        for code in (1,2,3,5,6):
            with self.assertRaises(RuntimeError):self.hardware(code).observe(allow_target_rejected=True)

    def test_cartesian_send_does_not_send_rejected_targets_gripper(self):
        h=self.hardware(0)
        h.arm.GetArmLowSpdInfoMsgs.return_value=NS(**{f'motor_{i}':NS(foc_status=NS(driver_enable_status=True)) for i in range(1,7)})
        target={'cartesian_sdk':[1,2,3,4,5,6],'gripper_m':0}
        h.send(target);h.arm.EndPoseCtrl.assert_called_once_with(1,2,3,4,5,6)
        h.arm.MotionCtrl_2.assert_called_once_with(0x01,0x00,h.config['limits']['speed_percent'],0x00)
        h.arm.GripperCtrl.assert_not_called()
        h.send_gripper(target);h.arm.GripperCtrl.assert_called_once()
        blocked=self.hardware(4)
        with self.assertRaises(TargetRejected):blocked.send_gripper(target)
        blocked.arm.GripperCtrl.assert_not_called()

    def test_selected_session_speed_reaches_controller(self):
        h=self.hardware(0)
        h.config=dict(h.config,limits=dict(h.config['limits'],speed_percent=37))
        h.arm.GetArmLowSpdInfoMsgs.return_value=NS(**{f'motor_{i}':NS(foc_status=NS(driver_enable_status=True)) for i in range(1,7)})
        h.send({'cartesian_sdk':[1,2,3,4,5,6],'gripper_m':0})
        h.arm.MotionCtrl_2.assert_called_once_with(0x01,0x00,37,0x00)

if __name__=='__main__':unittest.main()
