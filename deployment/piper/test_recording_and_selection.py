import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock,patch
import numpy as np
import cv2
import server
from common import read_config,selected_checkpoint,norm_path
from inference_recording import InferenceRecording

class NewFeaturesTests(unittest.TestCase):
    def test_checkpoint_selection_loads_and_persists_new_folder_after_unload(self):
        with tempfile.TemporaryDirectory() as d,patch.object(server,'ROOT',Path(d)):
            root=Path(d);folder=root/'new';folder.mkdir()
            (folder/'model.safetensors').write_bytes(b'weights')
            (folder/'norm_stats.json').write_text('{}')
            with patch.object(server,'read_config',return_value=read_config()):m=server.Manager()
            m.policy=Mock();m.policy.poll.return_value=None;m.policy_ready=True;m.state_input='on'
            with self.assertRaisesRegex(ValueError,'Unload'):
                m.action('load',{'checkpoint_path':str(folder),'state_input':'on'})
            m.policy.poll.return_value=0;m.policy_ready=False
            with patch.object(m,'spawn',return_value=Mock()):
                m.action('load',{'checkpoint_path':str(folder),'state_input':'on'})
            self.assertEqual(m.config['checkpoint'],str(folder))
            self.assertEqual(m.config['asset_id'],'auto')
            self.assertEqual(norm_path(m.config),folder/'norm_stats.json')
            self.assertEqual(json.loads((root/'config.json').read_text())['checkpoint'],str(folder))

    def test_bad_checkpoint_does_not_change_selection(self):
        c=read_config()
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'model.safetensors'):selected_checkpoint(c,d)
        self.assertEqual(c['checkpoint'],read_config()['checkpoint'])

    def test_head_video_writes_continuously_without_inference_calls(self):
        with tempfile.TemporaryDirectory() as d:
            events=[];image=np.zeros((480,640,3),np.uint8);image[:,:,0]=220
            rec=InferenceRecording(lambda:(image,time.monotonic()),d,'/selected/ckpt',lambda kind,**x:events.append((kind,x)))
            rec.start()
            deadline=time.monotonic()+4
            while time.monotonic()<deadline:
                if (Path(d)/'head.partial.mp4').exists() and any(k=='recording_started' for k,_ in events):break
                time.sleep(.02)
            time.sleep(.16);rec.stop()
            self.assertFalse(rec.thread.is_alive());self.assertTrue((Path(d)/'head.mp4').is_file())
            meta=json.loads((Path(d)/'head.json').read_text())
            self.assertGreaterEqual(meta['frames'],2);self.assertEqual(meta['missing_frames'],0)
            self.assertEqual(meta['checkpoint'],'/selected/ckpt')
            cap=cv2.VideoCapture(str(Path(d)/'head.mp4'));ok,frame=cap.read();cap.release()
            self.assertTrue(ok);self.assertEqual(frame.shape,(480,640,3))
            self.assertGreater(frame[:,:,2].mean(),frame[:,:,0].mean()+100) # RGB red converted correctly
            self.assertEqual(events[-1][0],'recording_saved')

    def test_video_source_failure_is_reported_not_raised_in_control(self):
        with tempfile.TemporaryDirectory() as d:
            events=[]
            rec=InferenceRecording(Mock(side_effect=RuntimeError('frame source failed')),d,'ckpt',lambda kind,**x:events.append((kind,x)))
            rec.start();rec.thread.join(timeout=4)
            self.assertFalse(rec.thread.is_alive());self.assertEqual(events[-1][0],'recording_error')
            self.assertIn('frame source failed',events[-1][1]['error'])

    def test_prepare_passes_recording_options_and_uses_same_log_directory(self):
        with tempfile.TemporaryDirectory() as d,patch.object(server,'ROOT',Path(d)),patch.object(server,'read_config',return_value=read_config()):
            m=server.Manager();m.policy_ready=True
            with patch.object(m,'spawn',return_value=Mock()) as spawn:
                m.action('prepare',{'prompt':'cube','head_only':False,'fps':30,'steps':50,'threshold':.8,'record_video':True,
                                    'speed_percent':37,'gripper_wait':True})
            self.addCleanup(m.log.close)
            options=json.loads(spawn.call_args.args[0][-1])
            self.assertTrue(options['record_video']);self.assertEqual(options['record_directory'],m.run_directory)
            self.assertEqual(options['speed_percent'],37);self.assertTrue(options['gripper_wait'])
            snapshot=json.loads((Path(m.run_directory)/'resolved_config.json').read_text())
            self.assertEqual(snapshot['options']['speed_percent'],37)
            self.assertTrue((Path(m.run_directory)/'session.log').is_file())

if __name__=='__main__':unittest.main()
