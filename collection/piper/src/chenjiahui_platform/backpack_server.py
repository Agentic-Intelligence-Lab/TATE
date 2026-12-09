"""Hardware-free model worker and synthetic WebSocket verification."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from .backpack_contract import ROLES, PROMPT, profile, validate_selection, sha


def synthetic(state=None, roles=ROLES, *, prompt=PROMPT):
    import numpy as np
    return dict(state=np.asarray(state if state is not None else [0]*14, dtype=np.float32),
        images={role:np.full((224,224,3), 35+i*45, np.uint8) for i,role in enumerate(roles)},
        prompt=prompt, rtc_prefix_request=dict(request_id=1,generation=0,length=0,actions=[]))


def check_client(client, expected):
    import numpy as np
    if client.get_server_metadata() != expected:
        raise ValueError('Exact backpack server identity mismatch')
    rows = []
    observation = synthetic(roles=expected["camera_roles"], prompt=expected["canonical_prompt"])
    first = client.infer(observation)
    for d in (0, 1, 8):
        obs = synthetic([.01*i for i in range(14)], expected["camera_roles"], prompt=expected["canonical_prompt"])
        physical = np.asarray(first['actions'])[:d].copy()
        obs['rtc_prefix_request'] = dict(request_id=d+2,generation=d,length=d,actions=physical.tolist())
        start = time.monotonic()
        output = client.infer(obs)
        actions = np.asarray(output['actions'])
        if actions.shape != (expected['action_horizon'],14) or not np.isfinite(actions).all():
            raise ValueError('Invalid model output shape')
        if not np.array_equal(actions[:d], physical):
            raise ValueError('RTC prefix did not preserve absolute commands')
        if output['rtc_prefix'] != dict(request_id=d+2,generation=d,length=d):
            raise ValueError('RTC response identity mismatch')
        rows.append(dict(prefix=d, shape=list(actions.shape), finite=True,
                         preserved=True, latency_ms=1000*(time.monotonic()-start)))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--launch', required=True)
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    from .registry import ProjectRegistry
    from .inference_session import InferenceSelection
    launch_path = Path(args.launch)
    launch = json.loads(launch_path.read_text())
    from .paths import WorkspacePaths
    registry = ProjectRegistry(WorkspacePaths.discover())
    selection = InferenceSelection(**launch['selection'])
    asset, preview = validate_selection(registry, selection, full_hash=not args.probe)
    if preview['selection_contract'] != launch['selection_contract']:
        raise ValueError('Sealed backpack launch changed')
    cfg = profile(registry, asset.model_id)
    root = registry.paths.root
    vendor = root / cfg['runtime_root']
    sys.path[:0] = [str(vendor/'runtime/src'), str(vendor/'runtime/packages/openpi-client/src')]
    expected = launch['server_metadata']
    from .prompt_overrides import resolve
    prompts = resolve(asset.model_id, asset.task_prompt, selection.runtime_prompts)
    if expected['canonical_prompt'] != prompts[0] or tuple(expected.get('runtime_prompts', ())) != selection.runtime_prompts:
        raise ValueError('Sealed backpack prompts differ from selection')
    if args.probe:
        from openpi_client.websocket_client_policy import WebsocketClientPolicy
        client = WebsocketClientPolicy(host='127.0.0.1', port=args.port)
        rows = check_client(client, expected)
        (launch_path.parent/'transport_check.json').write_text(json.dumps(dict(status='pass',checks=rows),indent=2))
        print('BACKPACK_TRANSPORT_PREFLIGHT_OK', flush=True)
        return
    # Offline tokenizer resolution, scoped to this owned worker; no global cache writes.
    from openpi.shared import download
    original = download.maybe_download
    tokenizer = root / cfg['tokenizer']
    download.maybe_download = lambda path, **kwargs: tokenizer if str(path)=='gs://big_vision/paligemma_tokenizer.model' else original(path, **kwargs)
    from .backpack_policy import build_policy, raw_observation
    policy = build_policy(asset.manifest_path.parent, 'cuda:0', cfg, runtime_prompt=prompts[0])
    # Prove every physical view reaches the model and all four masks are true.
    inputs = policy.policy._input_transform(raw_observation(synthetic(roles=policy.roles, prompt=prompts[0]), policy.roles, runtime_prompt=prompts[0]))
    if tuple(inputs['image']) != tuple(cfg['contract']['model_camera_keys']) or not all(inputs['image_mask'].values()):
        raise ValueError('Model camera input contract failed')
    warmup = policy.infer(synthetic(roles=policy.roles, prompt=prompts[0]))
    ready = dict(metadata=expected, pid=os.getpid(), port=args.port,
                 camera_masks={k:bool(v) for k,v in inputs['image_mask'].items()},
                 action_shape=list(warmup['actions'].shape))
    temporary = launch_path.parent/'ready.json.tmp'
    temporary.write_text(json.dumps(ready,indent=2))
    os.replace(temporary, launch_path.parent/'ready.json')
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    WebsocketPolicyServer(policy, host='127.0.0.1', port=args.port, metadata=expected).serve_forever()

if __name__ == '__main__':
    main()
