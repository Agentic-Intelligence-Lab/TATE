import unittest
from unittest.mock import patch,Mock
import test_preview
from execution_options import validate_options

class ValidationTests(unittest.TestCase):
    def options(self):return {'prompt':' cube ','head_only':False,'fps':5,'steps':1,'threshold':.5}
    def test_normalize(self):
        x=validate_options(self.options());self.assertEqual(x['prompt'],'cube');self.assertEqual(x['fps'],5.)
    def test_requested_defaults_are_accepted(self):
        x=self.options();x.update(fps=30,steps=50,threshold=.8)
        self.assertEqual(validate_options(x),{'prompt':'cube','head_only':False,'fps':30.,'steps':50,'threshold':.8,'speed_percent':20,'gripper_wait':False})
    def test_arx_maximum_frequency(self):
        x=self.options();x['fps']=50
        self.assertEqual(validate_options(x)['fps'],50)
    def test_each_field_explains_its_rejection(self):
        for key,value,message in [('fps',51,'Action pacing'),('fps',float('nan'),'Action pacing'),
             ('fps','', 'Action pacing'),('steps',51,'Steps per inference'),('steps',1.5,'Steps per inference'),
             ('steps',True,'Steps per inference'),('threshold',50,'Gripper close threshold'),
             ('speed_percent',0,'Motion speed'),('speed_percent',101,'Motion speed'),('speed_percent',1.5,'Motion speed'),('speed_percent',True,'Motion speed'),('gripper_wait','true','Gripper wait'),('prompt',' ','Prompt'),('head_only','true','Head-only')]:
            with self.subTest(key=key,value=value):
                x=self.options();x[key]=value
                with self.assertRaisesRegex(ValueError,message):validate_options(x)
    def test_invalid_settings_leave_live_preview_running(self):
        helper=test_preview.PreviewTests('test_preview_without_model_never_starts_robot_runner')
        try:
            m=helper.manager();m.policy_ready=True;m.preview=Mock();m.preview.poll.return_value=None
            x=self.options();x['fps']=51
            with patch.object(m,'spawn') as spawn:
                with self.assertRaisesRegex(ValueError,'Action pacing'):m.action('prepare',x)
                spawn.assert_not_called();m.preview.stdin.write.assert_not_called();m.preview.wait.assert_not_called()
        finally:helper.doCleanups()
if __name__=='__main__':unittest.main()
