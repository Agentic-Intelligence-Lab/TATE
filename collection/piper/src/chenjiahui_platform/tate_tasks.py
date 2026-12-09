"""Custom task setup; reuse the original collector without opening hardware here."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import subprocess
from datetime import datetime, timezone

from .collection_adapter import collection_preview, launch_collection
from .errors import ConfigError
from .paths import WorkspacePaths
from .registry import ProjectRegistry


def prepare_task(source: Path, task_name: str, prompt: str, save_dir: str) -> dict:
    task_name, prompt = task_name.strip(), prompt.strip()
    if not task_name or len(task_name) > 120:
        raise ConfigError("Task name must contain 1–120 characters.")
    if not prompt or len(prompt) > 2000:
        raise ConfigError("Prompt must contain 1–2000 characters.")
    if any(ord(c) < 32 and c not in '\n\t' for c in task_name + prompt):
        raise ConfigError("Task name and prompt cannot contain control characters.")
    if not save_dir.strip():
        raise ConfigError("Choose a save directory.")
    destination = Path(save_dir).expanduser()
    if not destination.is_absolute() or '..' in destination.parts:
        raise ConfigError("Save directory must be an absolute path without .. components.")
    if any(p.is_symlink() for p in (destination, *destination.parents)):
        raise ConfigError("Save directory cannot contain symbolic links.")
    destination = destination.resolve()
    original = Path('/home/ps/Documents/chenjiahui')
    if destination == original or original in destination.parents:
        raise ConfigError("Choose a save directory outside the original project.")
    identity = {'task_name': task_name, 'prompt': prompt, 'save_dir': str(destination),
                'output_format': 'lerobot_v3_arx8090_v1'}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    project_id = 'task_' + digest[:16]
    workspace = destination / project_id
    if workspace.is_symlink():
        raise ConfigError("Task directory cannot be a symbolic link.")
    project = json.loads((source / 'projects/tate/project.json').read_text())
    project['project_id'] = project_id
    project['display_name'] = task_name
    project['task']['prompt'] = prompt
    project['task']['annotation_family'] = project_id
    item = dict(project['collection']['types'][0])
    item.update(display_name=task_name, dataset_name=f'{project_id}_hard_package_c0001',
                task_prompt=prompt, annotation_family=project_id,
                protocol_id=f'{project_id}_v0001', num_episodes=2000)
    project['collection']['types'] = [item]
    project_text = json.dumps(project, ensure_ascii=False, indent=2) + '\n'
    # Publish a complete task workspace atomically; never rewrite an existing task.
    destination.mkdir(parents=True, exist_ok=True)
    if not workspace.exists():
        with tempfile.TemporaryDirectory(prefix='.tate-setup-', dir=destination) as temporary:
            staging = Path(temporary) / project_id
            staging.mkdir()
            for name in ('src', 'profiles'):
                shutil.copytree(source / name, staging / name,
                                ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            shutil.copy2(source / '.chenjiahui-root', staging / '.chenjiahui-root')
            config_dir = staging / 'projects' / project_id
            config_dir.mkdir(parents=True)
            (config_dir / 'project.json').write_text(project_text)
            binding = staging / 'state/hardware_setup'
            binding.mkdir(parents=True)
            shutil.copy2(source / 'state/hardware_setup/can_binding.json', binding / 'can_binding.json')
            (staging / 'task_settings.json').write_text(json.dumps(identity, ensure_ascii=False, indent=2)+'\n')
            staging.rename(workspace)
    paths = WorkspacePaths(workspace)
    settings = paths.require_regular_file(workspace / 'task_settings.json')
    config = paths.require_regular_file(workspace / 'projects' / project_id / 'project.json')
    if json.loads(settings.read_text()) != identity or config.read_text() != project_text:
        raise ConfigError("Existing task settings differ. Choose a new save directory.")
    preview = collection_preview(ProjectRegistry(paths), project_id, 'hard_package')
    return {'task_name': task_name, 'prompt': prompt, 'workspace': str(workspace),
            'project_id': project_id, 'dataset_path': str(workspace / 'lerobot'),
            'capture_dataset_path': preview['storage']['normal'], 'output_format': 'v3.0',
            'preview': preview}


def launch_task(result: dict) -> int:
    registry = ProjectRegistry(WorkspacePaths(Path(result['workspace'])))
    preview = collection_preview(registry, result['project_id'], 'hard_package')
    code = launch_collection(registry, result['project_id'], 'hard_package',
                             confirmation=f"{result['project_id']}/hard_package",
                             confirmation_token=preview['launch_confirmation_token'])
    if code != 0:
        raise ConfigError(f'Capture exited with code {code}. Raw files are retained; v3 export was not run.')
    export_workspace(Path(result['workspace']))
    return 0


def export_workspace(workspace: Path) -> dict:
    """Explicit disk-only export; also runs after a successful collector shutdown."""
    paths = WorkspacePaths(workspace)
    registry = ProjectRegistry(paths)
    project = registry.get_project(paths.root.name)
    layout = paths.collection_layout(project.project_id, 'hard_package', 'capture_c0001', 'demonstrations')
    python = Path('/home/ps/miniconda3/envs/evorl/bin/python')
    if not python.is_file():
        raise ConfigError('The existing LeRobot v3 interpreter is unavailable; raw captures are retained.')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
    run = paths.storage_path(Path('runs/export_v3') / stamp)
    run.mkdir(parents=True)
    cache = paths.storage_path('state/export_cache')
    cache.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for key in ('LD_PRELOAD', 'LD_LIBRARY_PATH', 'PYTHONHOME'):
        env.pop(key, None)
    env.update(PYTHONPATH=str(Path(__file__).resolve().parents[1]),
        PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
        HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', HF_HOME=str(cache),
        OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
        PATH='/home/ps/miniconda3/envs/evorl/bin:/usr/local/bin:/usr/bin:/bin')
    outputs = {}
    for stream in ('normal', 'normal_failures', 'dagger', 'dagger_failures'):
        capture = layout[stream]
        info = capture / 'meta/info.json'
        if not info.is_file() or json.loads(info.read_text()).get('total_episodes', 0) == 0:
            continue
        destination = paths.storage_path('lerobot' if stream == 'normal' else f'lerobot_{stream}')
        log_path = run / f'{stream}.log'
        with log_path.open('x') as log:
            completed = subprocess.run([str(python), '-m', 'chenjiahui_platform.tate_export_v3',
                '--source', str(capture), '--destination', str(destination)],
                env=env, cwd=paths.root, stdout=log, stderr=subprocess.STDOUT, check=False)
        if completed.returncode != 0:
            raise ConfigError(f'LeRobot v3 export failed. Raw captures are retained. See {log_path}')
        outputs[stream] = str(destination)
    (run / 'result.json').write_text(json.dumps(outputs, indent=2)+'\n')
    return outputs


def gui(source: Path) -> None:
    from PyQt5 import QtCore, QtGui, QtWidgets
    import queue
    import threading

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    screen = app.primaryScreen().availableGeometry()
    body_px = max(24, min(34, round(screen.height() / 80)))
    font = QtGui.QFont('DejaVu Sans')
    font.setPixelSize(body_px)
    app.setFont(font)
    events = queue.Queue()
    active = False

    class TaskWindow(QtWidgets.QWidget):
        def closeEvent(self, event):
            if active:
                QtWidgets.QMessageBox.information(self, 'Recording in progress',
                    'Recording or LeRobot v3 export is still running. Wait until it finishes.')
                event.ignore()
            else:
                event.accept()

    window = TaskWindow()
    window.setWindowTitle('TATE | Three-Camera Data Collection')
    window.resize(min(1700, screen.width()-100), min(1400, screen.height()-120))
    window.setMinimumSize(min(1100, screen.width()-100), min(1000, screen.height()-120))
    window.setStyleSheet('\n        QWidget { background: #f6f7f9; color: #182334; }\n        QLineEdit, QPlainTextEdit { background: white; border: 1px solid #aeb8c5;\n            border-radius: 6px; padding: 12px; selection-background-color: #c8ddfa; }\n        QPushButton { background: #e7ecf3; border: 1px solid #aeb8c5;\n            border-radius: 6px; padding: 14px 20px; }\n        QPushButton:hover { background: #d9e5f6; }\n        QPushButton:disabled { color: #7a8493; background: #eceff3; }\n    ')
    layout = QtWidgets.QVBoxLayout(window)
    layout.setContentsMargins(32, 26, 32, 26)
    layout.setSpacing(12)
    title = QtWidgets.QLabel('Set Up a Collection Task')
    title_font = QtGui.QFont(font)
    title_font.setPixelSize(round(body_px*1.5))
    title_font.setBold(True)
    title.setFont(title_font)
    layout.addWidget(title)
    subtitle = QtWidgets.QLabel('3 cameras | 640 × 480 | 30 FPS')
    layout.addWidget(subtitle)
    notice = QtWidgets.QLabel('Passive recorder. LeRobot v3 output is exported after the recording window closes.')
    notice.setWordWrap(True)
    layout.addWidget(notice)
    layout.addWidget(QtWidgets.QLabel('Task name (any language)'))
    name = QtWidgets.QLineEdit()
    name.setObjectName('taskName')
    layout.addWidget(name)
    layout.addWidget(QtWidgets.QLabel('Prompt (task description stored with the dataset)'))
    prompt = QtWidgets.QPlainTextEdit()
    prompt.setObjectName('taskPrompt')
    prompt.setMinimumHeight(body_px*5)
    layout.addWidget(prompt, 1)
    layout.addWidget(QtWidgets.QLabel('Save directory (the full dataset path appears below)'))
    location = QtWidgets.QHBoxLayout()
    path = QtWidgets.QLineEdit(str(Path.home() / 'Documents/tate_datasets'))
    path.setObjectName('saveDirectory')
    location.addWidget(path, 1)
    browse_button = QtWidgets.QPushButton('Browse...')
    location.addWidget(browse_button)
    layout.addLayout(location)
    status = QtWidgets.QLabel('Enter the task details, then save and preview. Changing the name or prompt creates a separate task directory.')
    status.setObjectName('status')
    status.setWordWrap(True)
    layout.addWidget(status)
    output = QtWidgets.QPlainTextEdit()
    output.setObjectName('pathPreview')
    output.setReadOnly(True)
    layout.addWidget(output, 2)
    buttons = QtWidgets.QHBoxLayout()
    preview_button = QtWidgets.QPushButton('Save Settings && Preview Path')
    preview_button.setObjectName('previewButton')
    buttons.addWidget(preview_button)
    buttons.addStretch(1)
    start_button = QtWidgets.QPushButton('Open Recording Window')
    start_button.setObjectName('recordButton')
    buttons.addWidget(start_button)
    layout.addLayout(buttons)
    preferences = source / 'state/tate_last_task.json'
    try:
        saved = json.loads(preferences.read_text())
        if all(isinstance(saved.get(key), str) for key in ('task_name', 'prompt', 'save_dir')):
            name.setText(saved['task_name'])
            prompt.setPlainText(saved['prompt'])
            path.setText(saved['save_dir'])
    except (OSError, ValueError, TypeError):
        pass
    hardware_enabled = os.environ.get('TATE_ALLOW_HARDWARE') == '1'
    start_button.setEnabled(hardware_enabled)

    def browse():
        chosen = QtWidgets.QFileDialog.getExistingDirectory(window, 'Choose a save directory', path.text())
        if chosen:
            path.setText(chosen)

    def prepare():
        result = prepare_task(source, name.text(), prompt.toPlainText(), path.text())
        preferences.parent.mkdir(parents=True, exist_ok=True)
        saved = {'task_name': result['task_name'], 'prompt': result['prompt'],
                 'save_dir': str(Path(path.text()).expanduser().resolve())}
        temporary = preferences.with_suffix('.tmp')
        temporary.write_text(json.dumps(saved, ensure_ascii=False, indent=2)+'\n')
        temporary.replace(preferences)
        output.setPlainText(f"Task: {result['task_name']}\nPrompt: {result['prompt']}\n\nDataset path: LeRobot v3.0 (for training)\n{result['dataset_path']}\n\nOriginal capture files (preserved):\n{result['capture_dataset_path']}\n\nRun logs:\n{result['workspace']}/runs")
        return result

    def preview():
        try:
            prepare()
            status.setText('Settings saved. Ready to open the recording window.' if hardware_enabled
                else 'Settings saved. Hardware is disabled in development mode.')
        except Exception as exc:
            QtWidgets.QMessageBox.warning(window, 'Configuration error', str(exc))

    def set_busy(busy):
        for widget in (name, prompt, path, browse_button, preview_button):
            widget.setEnabled(not busy)
        start_button.setEnabled(not busy and hardware_enabled)

    def start():
        nonlocal active
        if active or not hardware_enabled:
            return
        try:
            result = prepare()
        except Exception as exc:
            QtWidgets.QMessageBox.warning(window, 'Configuration error', str(exc))
            return
        active = True
        set_busy(True)
        status.setText('Record and review in the recording window. After closing it, wait here for LeRobot v3 export to finish.')

        def worker():
            try:
                events.put(('done', launch_task(result)))
            except Exception as exc:
                events.put(('error', str(exc)))
        threading.Thread(target=worker, daemon=False).start()

    def poll():
        nonlocal active
        try:
            kind, value = events.get_nowait()
        except queue.Empty:
            return
        active = False
        set_busy(False)
        status.setText('Recording and LeRobot v3 export finished.' if kind == 'done' else str(value))

    browse_button.clicked.connect(browse)
    preview_button.clicked.connect(preview)
    start_button.clicked.connect(start)
    timer = QtCore.QTimer(window)
    timer.timeout.connect(poll)
    timer.start(200)
    window.show()
    app.exec_()


def main() -> int:
    source = WorkspacePaths.discover().root
    if sys.argv[1:2] == ['gui']:
        gui(source)
        return 0
    if sys.argv[1:2] == ['configure']:
        parser = argparse.ArgumentParser(description='Save a custom task and preview its paths without accessing hardware')
        parser.add_argument('--task-name', required=True)
        parser.add_argument('--prompt', required=True)
        parser.add_argument('--save-dir', required=True)
        args = parser.parse_args(sys.argv[2:])
        try:
            print(json.dumps(prepare_task(source, args.task_name, args.prompt, args.save_dir), ensure_ascii=False, indent=2))
            return 0
        except (ConfigError, OSError) as exc:
            parser.exit(2, str(exc)+'\n')
    if sys.argv[1:2] == ['export']:
        parser = argparse.ArgumentParser(description='Export preserved capture files to LeRobot v3; no hardware access')
        parser.add_argument('--workspace', required=True, type=Path)
        args = parser.parse_args(sys.argv[2:])
        try:
            print(json.dumps(export_workspace(args.workspace), ensure_ascii=False, indent=2))
            return 0
        except (ConfigError, OSError, ValueError) as exc:
            parser.exit(2, str(exc)+'\n')
    from .cli import main as original_main
    return original_main()


if __name__ == '__main__':
    raise SystemExit(main())
