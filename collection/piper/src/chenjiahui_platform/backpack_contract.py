"""Exact, project-scoped deployment contract for the completed backpack CL run."""
from pathlib import Path
import hashlib
import json
from .config import canonical_digest, read_json_object
from .checkpoint_assets import verify_checkpoint_asset
from .errors import ConfigError

MODEL_ID = 'pi05_backpack_cl_4cam_h10_rtc'
CONFIG_NAME = 'pi05_piper_backpack_towel_v2_4cam_ah10'
PROMPT = 'Put the towel into the backpack, zip it closed, then place the backpack in the basket.'
ROLES = ('head', 'left_wrist', 'right_wrist', 'front_view')
MODEL_KEYS = ('base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb', 'head_right_0_rgb')
ADAPTER = 'backpack_pi05_runtime_v1'
STRATEGY = 'backpack_pi05_rtc_prefix_v1'
PROFILE = 'projects/backpack/inference.json'
SOURCE_FILES = ('can_binding.py', 'backpack_contract.py', 'backpack_policy.py', 'backpack_server.py',
                'backpack_runtime.py', 'backpack_client.py', 'rtc_prefix.py',
                'inference_runtime.py', 'prompt_overrides.py', 'checkpoint_assets.py', 'inference_session.py', 'rise_logistics_client.py')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(8*1024*1024), b''):
            h.update(data)
    return h.hexdigest()


def fingerprint():
    root = Path(__file__).parent
    return canonical_digest({name:sha(root/name) for name in SOURCE_FILES})


NEW_MODEL_ID = 'pi05_backpack_600_3cam_h20_rtc'
PROFILES = {MODEL_ID: PROFILE, NEW_MODEL_ID: 'projects/backpack/inference_h20_3cam.json'}

def profile(registry, model_id=MODEL_ID):
    if model_id not in PROFILES:
        raise ConfigError('Unknown backpack model: ' + model_id)
    return read_json_object(registry.paths, registry.paths.contained(PROFILES[model_id]))


def check_dependencies(registry, config):
    for relative, expected in config['runtime_files'].items():
        path = registry.paths.storage_path(relative)
        registry.paths.require_no_symlink_components(path)
        if not path.is_file() or sha(path) != expected:
            raise ConfigError(f'Backpack runtime dependency mismatch: {relative}')
    # External robot/runtime paths are existing read-only integration dependencies.
    for identifier, expected in config['external_dependencies'].items():
        path = external_path(registry, identifier)
        if not path.is_file() or path.is_symlink() or sha(path) != expected:
            raise ConfigError(f'Backpack external dependency changed: {identifier}')


def external_path(registry, identifier):
    from .inference_runtime import _load_runtime_settings
    settings = _load_runtime_settings(registry, None)
    category, relative = identifier.split(':', 1)
    bases = {'rise': settings.rise_client_path.parents[2], 'robot': settings.robot_runtime_root}
    suffix = Path(relative)
    if suffix.is_absolute() or '..' in suffix.parts or category not in bases:
        raise ConfigError('Invalid read-only dependency reference')
    base = bases[category].resolve()
    path = base / suffix
    path.resolve().relative_to(base)
    return path


def preview(registry, project_id, asset, strategy):
    if project_id != 'backpack' or asset.project_id != project_id:
        raise ConfigError('Backpack project mismatch')
    cfg = profile(registry, asset.model_id)
    project = registry.get_project(project_id)
    robot = registry.load_profile('robots', project.robot_profile)
    policy = registry.load_profile('policies', cfg.get('policy_profile', 'pi05_backpack_h10_4cam'))
    errors = list(verify_checkpoint_asset(asset, verify_hashes=False)['errors'])
    checks = {
        'model identity': asset.model_id in PROFILES and asset.identity in cfg['assets'],
        'asset pin': cfg['assets'].get(asset.identity) == canonical_digest(asset.raw),
        'prompt': asset.task_prompt == PROMPT,
        'action/camera contract': asset.raw['contract'] == cfg['contract'],
        'implementation pin': cfg['implementation_sha256'] == fingerprint(),
        'robot pin': cfg['robot_sha256'] == robot.digest,
        'policy pin': cfg['policy_sha256'] == policy.digest,
        'project pin': cfg['project_sha256'] == project.digest,
        'RTC strategy': strategy == 'rtc_prefix',
        'import status': asset.status in ('import_verified', 'offline_validated'),
        'enabled': project.enabled and cfg.get('enabled') is True,
    }
    errors += [f'Backpack {key} mismatch' for key, valid in checks.items() if not valid]
    contract = dict(project_sha256=project.digest, asset_manifest_sha256=canonical_digest(asset.raw),
        profile_sha256=canonical_digest(cfg), robot_profile_sha256=robot.digest,
        policy_profile_sha256=policy.digest, implementation_sha256=fingerprint(),
        model_sha256=asset.model_sha256, norm_sha256=asset.norm_sha256,
        start_pose_contract=cfg['start_pose'], merge_strategy=strategy)
    ready = not errors
    execution_ready = ready and asset.status == 'offline_validated'
    capabilities = {key:ready for key in (
        'full_hash_gate_ready', 'project_enabled', 'asset_execution_ready', 'contract_ready',
        'task_prompt_match', 'project_mode_ready', 'runtime_adapter_ready', 'runtime_binding_ready',
        'start_pose_ready', 'active_control_ready', 'policy_ready', 'global_lock_ready',
        'rollout_review_ready', 'model_server_adapter_ready')}
    return dict(mock_ready=ready, project_id=project_id, merge_strategy=strategy,
        capabilities=capabilities, model_load_ready=ready, real_launch_ready=execution_ready,
        model_load_blockers=errors, real_launch_blockers=errors if execution_ready else errors + ['背包模型尚未通过离线推理验收'],
        selection_contract=contract, selection_contract_sha256=canonical_digest(contract),
        runtime_contract=dict(adapter_id=ADAPTER, implementation_sha256=fingerprint(),
            strategy='rtc_prefix', strategy_adapter_id=STRATEGY,
            strategy_implementation_sha256=fingerprint()))


def validate_selection(registry, selection, *, full_hash=False):
    from .checkpoint_assets import load_checkpoint_asset
    model, asset_id = selection.asset_identity.split('/')
    asset = load_checkpoint_asset(registry.paths, selection.project_id, model, asset_id)
    from .prompt_overrides import resolve
    resolve(asset.model_id, asset.task_prompt, selection.runtime_prompts)
    result = preview(registry, selection.project_id, asset, selection.merge_strategy)
    if not result['model_load_ready'] or result['selection_contract_sha256'] != selection.selection_contract_sha256:
        raise ConfigError('Backpack selection changed or failed: ' + '; '.join(result['model_load_blockers']))
    if full_hash:
        check = verify_checkpoint_asset(asset, verify_hashes=True)
        if check['errors']:
            raise ConfigError('; '.join(check['errors']))
        check_dependencies(registry, profile(registry, asset.model_id))
    return asset, result
