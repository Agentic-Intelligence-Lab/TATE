"""Temporary-directory checks; no GUI, subprocess, CAN, camera or real lock."""
from pathlib import Path
import json
import os
import sys
import tempfile
from unittest.mock import patch

source = Path(__file__).resolve().parent
sys.path.insert(0, str(source / 'src'))
from chenjiahui_platform.tate_tasks import prepare_task, launch_task
from chenjiahui_platform.errors import ConfigError

with tempfile.TemporaryDirectory() as temporary:
    base = Path(temporary).resolve()
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop('TATE_ALLOW_HARDWARE', None)
        with patch('subprocess.run', side_effect=AssertionError('subprocess reached')), patch('chenjiahui_platform.collection_adapter.collection_environment', side_effect=lambda root, env: (env, {'mode': 'offline_test'})):
            first = prepare_task(source, '杯子放置 / 测试', 'Place the cup on the shelf.\n保持杯口朝上。', str(base / 'custom path'))
            preview = first['preview']
            assert preview['task_prompt'] == 'Place the cup on the shelf.\n保持杯口朝上。'
            assert preview['display_name'] == '杯子放置 / 测试'
            assert preview['camera_contract']['capture_camera_roles'] == ['head', 'left_wrist', 'right_wrist']
            assert not preview['launch_ready']
            assert Path(first['dataset_path']).is_relative_to(base / 'custom path')
            assert not Path(first['dataset_path']).exists()
            config = Path(first['workspace']) / 'projects' / first['project_id'] / 'project.json'
            before = config.stat().st_mtime_ns
            again = prepare_task(source, first['task_name'], first['prompt'], str(base / 'custom path'))
            assert again['dataset_path'] == first['dataset_path']
            assert config.stat().st_mtime_ns == before
            changed = prepare_task(source, first['task_name'], 'A different prompt.', str(base / 'custom path'))
            assert changed['dataset_path'] != first['dataset_path']
            for name, prompt, location in [('', 'prompt', str(base)), ('task', '', str(base)), ('task', 'prompt', 'relative'), ('task', 'prompt', str(base / '..' / 'bad'))]:
                try:
                    prepare_task(source, name, prompt, location)
                except ConfigError:
                    pass
                else:
                    raise AssertionError('invalid input accepted')
            (base / 'link').symlink_to(base / 'custom path', target_is_directory=True)
            try:
                prepare_task(source, 'task', 'prompt', str(base / 'link'))
            except ConfigError:
                pass
            else:
                raise AssertionError('symlink destination accepted')
            try:
                launch_task(first)
            except ConfigError as exc:
                assert 'development mode' in str(exc)
            else:
                raise AssertionError('development gate did not block')
# Regression: validate the actual camera count and only the supported rate aliases.
from chenjiahui_platform.collection_adapter import _validate_dataset_camera_roles, _validate_dataset_task_metadata
roles = ('head', 'left_wrist', 'right_wrist')
features = {'observation.images.'+role: {'dtype': 'video', 'shape': [480,640,3],
    'names': ['height','width','channels'], 'video': {'width':640,'height':480,
    'channels':3,'codec':'h264','pix_fmt':'yuv420p','time_base':'1/1000000',
    'is_depth_map':False,'has_audio':False,'nominal_fps':30000/1001}} for role in roles}
features['timestamp'] = {'dtype':'float32'}
info={'features':features,'fps':30}
assert not _validate_dataset_camera_roles(info,Path('info.json'),roles,30,640,480)
features['observation.images.head']['video']['nominal_fps']=24
assert any('nominal_fps' in e for e in _validate_dataset_camera_roles(info,Path('info.json'),roles,30,640,480))
with tempfile.TemporaryDirectory() as temporary:
    root=Path(temporary); (root/'meta').mkdir()
    (root/'meta/tasks.jsonl').write_text(json.dumps({'task_index':0,'task':'test'})+'\n')
    (root/'meta/episodes.jsonl').write_text(json.dumps({'episode_index':0,'tasks':['test']})+'\n')
    d=root/'data/chunk-000';d.mkdir(parents=True);(d/'episode_000000.parquet').write_bytes(b'fixture')
    for role in roles:
        d=root/'videos/chunk-000'/('observation.images.'+role);d.mkdir(parents=True);(d/'episode_000000.mp4').write_bytes(b'fixture')
    info={'total_tasks':1,'total_episodes':1,'total_videos':3,'chunks_size':1000}
    assert not _validate_dataset_task_metadata(root,info,'test',roles)
    info['total_videos']=4
    assert any('total_videos' in e for e in _validate_dataset_task_metadata(root,info,'test',roles))
print('PASS: custom Unicode task/prompt, destination with spaces, config reuse, prompt isolation, validation and development gate; no hardware access.')
