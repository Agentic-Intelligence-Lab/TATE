"""Backpack Web adapter; reuses shared process ownership, locks and Piper stop/restore."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace
import uuid

from .backpack_contract import (ADAPTER, STRATEGY, PROMPT, ROLES, fingerprint,
                                profile, validate_selection, check_dependencies)
from .inference_runtime import (LogisticsPi05RuntimeAdapter, _ActiveControlContext,
                                _RestoreContext, InferenceRuntimeError)
from .inference_session import InferenceStateError


class BackpackPi05RuntimeAdapter(LogisticsPi05RuntimeAdapter):
    adapter_id = ADAPTER

    def __init__(self, registry, log_callback=None):
        super().__init__(registry, log_callback=log_callback)
        self.implementation_sha256 = fingerprint()
        self._backpack_metadata = None

    def strategy_fingerprint(self, strategy):
        if strategy != 'rtc_prefix':
            raise InferenceStateError('Backpack CL requires clean-prefix RTC')
        return STRATEGY, fingerprint()

    def _selection_parts(self, selection):
        if selection.project_id != 'backpack' or selection.merge_strategy != 'rtc_prefix':
            raise InferenceStateError('Backpack selection mismatch')
        model, asset = selection.asset_identity.split('/')
        return model, asset

    def validate_checkpoint(self, selection):
        validate_selection(self.registry, selection, full_hash=True)

    def _environment(self):
        env = dict(os.environ)
        env.pop('PYTHONHOME', None)
        env.update(CHENJIAHUI_ROOT=str(self.paths.root), PYTHONPATH=str(self.paths.root/'src'),
                   PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', JAX_PLATFORMS='cpu',
                   XLA_PYTHON_CLIENT_PREALLOCATE='false', OMP_NUM_THREADS='4',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        return env

    def load(self, selection):
        with self._lock:
            if self._process is not None:
                if self._loaded_selection == selection and self._process.poll() is None:
                    return
                raise InferenceStateError('Unload the current model first')
            asset, preview = validate_selection(self.registry, selection, full_hash=True)
            cfg = profile(self.registry, asset.model_id)
            contract = cfg['contract']
            run_id = 'backpack_server_' + uuid.uuid4().hex
            folder = self.paths.storage_path('runs/backpack/inference/'+run_id)
            folder.mkdir(parents=True)
            metadata = dict(project_id='backpack', model_id=asset.model_id, asset_id=asset.asset_id,
                global_step=asset.global_step, model_sha256=asset.model_sha256, norm_sha256=asset.norm_sha256,
                canonical_prompt=PROMPT, camera_roles=contract['camera_roles'], action_horizon=contract['action_horizon'],
                action_type='absolute', training_action_type='delta_joints_absolute_grippers',
                discrete_state_input=contract["discrete_state_input"], control_hz=30, inference_hz=3,
                merge_strategy='rtc_prefix', rtc_max_prefix=8,
                selection_contract_sha256=selection.selection_contract_sha256,
                implementation_sha256=fingerprint())
            from .prompt_overrides import metadata as prompt_metadata
            metadata = prompt_metadata(metadata, selection.runtime_prompts)
            launch = dict(selection=asdict(selection), selection_contract=preview['selection_contract'],
                          server_metadata=metadata)
            self._atomic_write_json(folder/'launch.json', launch)
            os.chmod(folder/'launch.json', 0o444)
            port = self._reserve_loopback_port()
            self._runtime_paths = SimpleNamespace(run_id=run_id, run_dir=folder, artifact_dir=folder,
                launch_contract_file=folder/'launch.json', ready_file=folder/'ready.json',
                ready_identity=dict(action_horizon=contract["action_horizon"]))
            self._host, self._port = '127.0.0.1', port
            self._backpack_metadata = metadata
            self._log_handle = (folder/'server.log').open('ab', buffering=0)
            command = [str(self.settings.model_python), '-m', 'chenjiahui_platform.backpack_server',
                       '--launch', str(folder/'launch.json'), '--port', str(port)]
            try:
                self._process = subprocess.Popen(command, cwd=self.paths.root, env=self._environment(),
                    stdin=subprocess.DEVNULL, stdout=self._log_handle, stderr=subprocess.STDOUT,
                    start_new_session=True)
                self._process_group_id = self._capture_owned_process_group(self._process)
                self._log('正在加载背包所选模型；该步骤不打开相机或 CAN')
                deadline = time.monotonic()+600
                while time.monotonic() < deadline:
                    if self._process.poll() is not None:
                        raise InferenceRuntimeError(f'Backpack server exited; see {folder}/server.log')
                    if (folder/'ready.json').is_file():
                        ready = json.loads((folder/'ready.json').read_text())
                        if ready['metadata'] != metadata or ready['pid'] != self._process.pid or ready['port'] != port:
                            raise InferenceRuntimeError('Backpack worker identity mismatch')
                        try:
                            self._health_check(self._host, port)
                            break
                        except OSError:
                            pass
                    time.sleep(.25)
                else:
                    raise InferenceRuntimeError('Backpack load timeout')
                self._loaded_selection = selection
                self._log('背包所选模型已就绪')
            except BaseException:
                if self._process is not None and self._process_group_id is None:
                    self._terminate_uncaptured_leader(self._process)
                    self._clear_process_state(close_log=True)
                else:
                    self.shutdown()
                raise

    def transport_preflight(self, selection):
        with self._lock:
            _, paths, _, port = self._require_loaded(selection)
            validate_selection(self.registry, selection)
            command = [str(self.settings.model_python), '-m', 'chenjiahui_platform.backpack_server',
                       '--launch', str(paths.launch_contract_file), '--port', str(port), '--probe']
            with (paths.artifact_dir/'transport.log').open('ab') as out:
                result = subprocess.run(command, cwd=self.paths.root, env=self._environment(),
                                        stdout=out, stderr=subprocess.STDOUT, timeout=180)
            report = paths.artifact_dir/'transport_check.json'
            if result.returncode or not report.is_file() or json.loads(report.read_text())['status'] != 'pass':
                raise InferenceRuntimeError(f'Backpack transport check failed: {paths.artifact_dir}/transport.log')
            self._transport_preflight_selection = selection
            self._log('RTC d=0/1/8 合成输入通信检查通过')

    def _standalone_restore_context(self, selection, *, artifact_dir=None):
        asset, preview = validate_selection(self.registry, selection)
        if not preview['real_launch_ready']:
            raise InferenceStateError('Backpack offline execution validation is incomplete')
        cfg = profile(self.registry, asset.model_id)
        check_dependencies(self.registry, cfg)
        if artifact_dir is None:
            artifact_dir = self.paths.storage_path('runs/backpack/inference/restore_'+uuid.uuid4().hex)
            artifact_dir.mkdir(parents=True)
        self._atomic_write_json(artifact_dir/'selection.json', preview['selection_contract'])
        robot = self.registry.load_profile('robots', self.registry.get_project('backpack').robot_profile).raw
        return _RestoreContext(artifact_dir, preview['selection_contract'], robot,
                               self._parse_start_pose_contract(cfg['start_pose']))

    def _active_control_context(self, selection):
        process, paths, host, port = self._require_loaded(selection)
        if self._transport_preflight_selection != selection:
            raise InferenceStateError('Load and validate the exact backpack model first')
        asset, preview = validate_selection(self.registry, selection)
        if not preview['real_launch_ready']:
            raise InferenceStateError('Backpack execution is not validated')
        launch = json.loads(paths.launch_contract_file.read_text())
        if launch['selection_contract'] != preview['selection_contract']:
            raise InferenceStateError('Backpack execution contract changed')
        self._health_check(host, port)
        check_dependencies(self.registry, profile(self.registry, asset.model_id))
        robot = self.registry.load_profile('robots', self.registry.get_project('backpack').robot_profile).raw
        return _ActiveControlContext(process, paths, host, port, preview['selection_contract'],
            asset, robot, self._parse_start_pose_contract(profile(self.registry, asset.model_id)['start_pose']))

    def _expected_server_metadata(self, context):
        return self._backpack_metadata

    def start_rollout(self, selection, *, record_capture=False):
        if record_capture:
            raise InferenceStateError('Backpack Web testing currently uses live inference without recording')
        return super().start_rollout(selection, record_capture=False)

    def _client_command(self, context, *, expected_contract_path, capture_dir):
        command = super()._client_command(context, expected_contract_path=expected_contract_path, capture_dir=None)
        command[command.index('chenjiahui_platform.rise_logistics_client')] = 'chenjiahui_platform.backpack_client'
        command[command.index('EXECUTE_LOGISTICS_PI05')] = 'EXECUTE_BACKPACK_CL'
        return command
