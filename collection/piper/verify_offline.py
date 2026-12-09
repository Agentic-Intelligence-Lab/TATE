"""Offline checks only. Never opens GUI, hardware, or the real lock."""
from pathlib import Path
import hashlib
import json
import os
import sys
from unittest.mock import patch

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / 'src'))
os.environ['CHENJIAHUI_ROOT'] = str(root)
from chenjiahui_platform.paths import WorkspacePaths
from chenjiahui_platform.registry import ProjectRegistry
from chenjiahui_platform import collection_adapter as adapter
from chenjiahui_platform.errors import ConfigError

for path in (root / 'src').rglob('*.py'):
    compile(path.read_bytes(), str(path), 'exec')
registry = ProjectRegistry(WorkspacePaths(root))
registry.validate_all_profiles()
project = registry.get_project('tate')
assert project.modes == ('human_collect',), project.modes
with patch.dict(os.environ, {}, clear=False):
    os.environ.pop('TATE_ALLOW_HARDWARE', None)
    for item in project.collection.types:
        preview = adapter.collection_preview(registry, 'tate', item.type_id)
        assert not preview['launch_ready']
        for value in preview['storage'].values():
            Path(value).relative_to(root)
    # Prove rejection occurs before config preflight, subprocesses or lock access.
    with patch.object(adapter, '_build_launch_plan', side_effect=AssertionError('preflight reached')), patch.object(adapter.subprocess, 'run', side_effect=AssertionError('subprocess reached')), patch.object(Path, 'open', side_effect=AssertionError('file open reached')):
        try:
            adapter.launch_collection(registry, 'tate', 'hard_package', confirmation='', confirmation_token='')
        except ConfigError as exc:
            assert 'development mode' in str(exc)
        else:
            raise AssertionError('hardware gate did not block')
for path, expected in adapter._integration_files(project.collection).items():
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path
manifest=json.loads((root/'UPSTREAM_SHA256.json').read_text())
upstream=Path(manifest['source'])
for name, expected in manifest['files'].items():
    assert hashlib.sha256((upstream/name).read_bytes()).hexdigest()==expected, ('upstream changed',name)
    if name.startswith(('src/','profiles/')) and name!='src/chenjiahui_platform/collection_adapter.py':
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected, ('copy changed',name)
assert not (root/'data').exists()
assert not (root/'runs').exists()
print('PASS: syntax, configs, three collection previews, isolated paths, development gate, pinned dependencies, upstream unchanged; no hardware/GUI/lock access.')
