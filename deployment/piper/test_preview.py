"""Camera preview process orchestration, without opening devices."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock,patch
import server

class PreviewTests(unittest.TestCase):
    def manager(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.p1=patch.object(server,'ROOT',self.root);self.p1.start();self.addCleanup(self.p1.stop)
        self.p2=patch.object(server,'read_config',return_value={'robot_python':'robot','model_python':'model','checkpoint':'/mock/checkpoint'});self.p2.start();self.addCleanup(self.p2.stop)
        return server.Manager()

    def test_preview_without_model_never_starts_robot_runner(self):
        m=self.manager();preview=Mock();preview.poll.return_value=None
        with patch.object(m,'spawn',return_value=preview) as spawn:
            m.action('preview_start',{})
        self.assertEqual(spawn.call_args.args,(['robot',str(self.root/'camera_preview.py')],'preview'))
        self.assertIsNone(m.runner);self.assertFalse(m.policy_ready)
        with patch.object(server,'checkpoint_status',return_value={}):self.assertTrue(m.snapshot()['preview_active'])
        m.action('heartbeat',{})
        self.assertEqual(json.loads(preview.stdin.write.call_args.args[0])['action'],'heartbeat')
        m.action('preview_stop',{});preview.wait.assert_called_once_with(timeout=8)
        self.assertIsNone(m.preview)

    def test_hardware_session_blocks_independent_preview(self):
        m=self.manager();m.runner=Mock();m.runner.poll.return_value=None
        with patch.object(m,'spawn') as spawn:
            with self.assertRaises(ValueError):m.action('preview_start',{})
            spawn.assert_not_called()

    def test_prepare_releases_preview_before_spawn(self):
        m=self.manager();m.policy_ready=True
        preview=Mock();preview.poll.return_value=None;m.preview=preview
        spawned=Mock()
        def spawn(*args):
            preview.wait.assert_called_once();self.assertIsNone(m.preview);return spawned
        with patch.object(m,'spawn',side_effect=spawn):
            m.action('prepare',{'prompt':'test','head_only':False,'fps':5,'steps':1,'threshold':.5})
        self.addCleanup(m.log.close)
        self.assertEqual(m.runner_kind,'runner')

    def test_stuck_preview_prevents_new_hardware_session(self):
        m=self.manager();m.policy_ready=True;m.preview=Mock();m.preview.poll.return_value=None
        m.preview.wait.side_effect=subprocess.TimeoutExpired('preview',8)
        with patch.object(m,'spawn') as spawn:
            with self.assertRaisesRegex(ValueError,'still closing'):m.action('prepare',{'prompt':'test','head_only':False,'fps':30,'steps':50,'threshold':.8})
            spawn.assert_not_called()

    def test_preview_exit_does_not_change_robot_phase(self):
        m=self.manager();m.phase='preparing';p=Mock();m.preview=p
        p.stdout=[json.dumps({'event':'preview_closed'})];p.wait.return_value=0
        m.monitor(p,'preview');self.assertEqual(m.phase,'preparing')

if __name__=='__main__':unittest.main()
