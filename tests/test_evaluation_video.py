import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from deployment.evaluation_video import EvaluationVideo, HeadPublisher


class EvaluationVideoTests(unittest.TestCase):
    def test_two_evaluations_create_two_playable_videos_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            ok, jpg = cv2.imencode('.jpg', np.full((480, 640, 3), 100, np.uint8))
            self.assertTrue(ok)
            video = EvaluationVideo(lambda _: (jpg.tobytes(), time.time_ns()), root=tmp)
            paths = []
            for _ in range(2):
                path = Path(video.start('/models/bowl_1106_e0100'))
                paths.append(path)
                time.sleep(.15)
                info = video.stop()
                self.assertFalse(info['recording'])
                self.assertIsNone(info['error'])
                self.assertEqual(path.parent.name, 'bowl_1106_e0100')
                self.assertRegex(path.parent.parent.name, r'^\d{4}-\d{2}-\d{2}$')
                cap = cv2.VideoCapture(str(path))
                valid, frame = cap.read()
                cap.release()
                self.assertTrue(valid)
                self.assertEqual(frame.shape, (480, 640, 3))
                self.assertTrue(path.with_suffix('.json').is_file())
                self.assertFalse(path.with_suffix('.partial.mp4').exists())
            self.assertNotEqual(paths[0], paths[1])

    def test_missing_camera_is_marked_instead_of_shortening_timeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = EvaluationVideo(lambda _: None, root=tmp)
            path = Path(video.start('/models/test'))
            time.sleep(.1)
            result = video.stop()
            self.assertGreater(result['missing_frames'], 0)
            self.assertEqual(result['frames'], result['missing_frames'])
            self.assertEqual(json.loads(path.with_suffix('.json').read_text())['fps'], 30)

    def test_write_failure_and_duplicate_start_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = EvaluationVideo(lambda _: None, root=tmp)
            video.start('/models/test')
            try:
                with self.assertRaises(RuntimeError):
                    video.start('/models/test')
            finally:
                video.stop()
            with patch('deployment.evaluation_video.cv2.VideoWriter') as writer:
                writer.return_value.isOpened.return_value = False
                with self.assertRaises(RuntimeError):
                    video.start('/models/test')

    def test_manager_stop_closes_video_even_without_running_robot(self):
        from deployment.control_ui import ProcessManager
        manager = ProcessManager()
        if manager._log_file:
            self.addCleanup(manager._log_file.close)
        manager.video = Mock()
        manager.stop()
        manager.video.stop.assert_called_once()

    def test_manager_resume_starts_new_video_for_selected_checkpoint(self):
        from deployment.control_ui import ProcessManager
        manager = ProcessManager()
        if manager._log_file:
            self.addCleanup(manager._log_file.close)
        manager.video = Mock()
        manager.process = Mock()
        manager.process.poll.return_value = None
        manager.mode = 'holding'
        manager.active_arm_mode = 'single'
        manager.master_fd = 10
        with patch.object(manager, '_robot_pid', return_value=42), patch('deployment.control_ui.os.write'):
            manager.resume(fps=20, n_action_steps=25, gripper_threshold=.5,
                tcp_offset_m=(.15, 0, 0), start_pose=False, prompt='test', arm_mode='single',
                checkpoint_dir=Path('/models/new_checkpoint'))
        manager.video.start.assert_called_once_with(Path('/models/new_checkpoint'))

    def test_publisher_samples_head_without_policy_inference(self):
        rig = Mock()
        rig.frame.return_value = type('Frame', (), dict(bgr=np.zeros((480, 640, 3), np.uint8), received_ns=123))()
        with tempfile.TemporaryDirectory() as tmp:
            publisher = HeadPublisher(rig, tmp)
            publisher.start()
            try:
                for _ in range(50):
                    if (Path(tmp)/'head.capture.jpg').exists():
                        break
                    time.sleep(.01)
                self.assertTrue((Path(tmp)/'head.capture.jpg').is_file())
            finally:
                publisher.stop()
        rig.frame.assert_called_with('head')


if __name__ == '__main__':
    unittest.main()
