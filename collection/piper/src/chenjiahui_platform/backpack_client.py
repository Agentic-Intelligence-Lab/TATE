"""Process-local four-camera adapter around the existing reviewed Piper client."""
import argparse
import copy
import contextlib
import json
from pathlib import Path
import time
from .backpack_contract import PROMPT, ROLES, profile, check_dependencies, validate_selection, external_path


def install_four_camera(rise, robot_profile, expected):
    import numpy as np
    from rise_compat import camera_coordinator
    roles = tuple(expected.get('camera_roles', ROLES))
    horizon = expected['action_horizon']
    camera_coordinator.CAMERAS = roles
    run_prompt = expected.get("canonical_prompt", PROMPT)
    rise.DEFAULT_PROMPT = run_prompt
    rise.ACTION_CHUNK_SIZE = horizon
    rise.SUPPORTED_CHECKPOINT_STEPS = (str(expected['global_step']),)
    rise.EXECUTE_CONFIRM_TOKEN = 'EXECUTE_BACKPACK_CL'
    def layout(args):
        if args.robot_cameras_json:
            raise ValueError('Backpack cameras are bound to the reviewed project profile')
        return {role:rise.camera_config_from_ref(robot_profile['cameras'][role]['serial'],
            fps=args.camera_fps,width=args.camera_width,height=args.camera_height) for role in roles}
    rise.resolve_camera_layout = layout
    def observation(*, state, images, prompt, actions_per_inference):
        from .backpack_policy import raw_observation
        converted = {role:rise.image_to_hwc_uint8(images[role]) for role in roles}
        raw_observation(dict(state=state, images=converted), roles)
        if actions_per_inference != horizon or prompt != run_prompt:
            raise ValueError('Backpack prompt/horizon mismatch')
        return dict(state=np.asarray(state,dtype=np.float32).copy(),
                    images={role:image.copy() for role,image in converted.items()}, prompt=run_prompt)
    rise.build_remote_observation = observation
    def capture(robot):
        raw = robot.capture_observation()
        state = rise.to_numpy(raw['observation.state']).astype(np.float32,copy=False)
        images = {role:rise.image_to_hwc_uint8(raw['observation.images.'+role]) for role in roles}
        info = {}
        for role in roles:
            camera = robot.cameras[role]
            logs = dict(getattr(camera,'logs',{}) or {})
            info[role] = dict(serial=getattr(camera,'serial_number',None),
                device=getattr(camera,'serial_number',None), shape=tuple(images[role].shape),
                dtype=str(images[role].dtype), timestamp_s=rise.timestamp_to_seconds(logs.get('timestamp_utc')),
                read_dt_s=float(logs.get('delta_timestamp_s',0) or 0))
        return state,images,info
    rise.capture_hardware_observation = capture
    def mock():
        images={role:np.full((224,224,3),i*45,np.uint8) for i,role in enumerate(roles)}
        info={role:dict(serial='mock',device='mock',shape=(224,224,3),dtype='uint8',timestamp_s=time.time()) for role in roles}
        return np.zeros(14,np.float32),images,info
    rise.build_mock_observation = mock
    def skew(info):
        values=[float(info[role]['timestamp_s']) for role in roles]
        return 1000*(max(values)-min(values))
    rise.camera_skew_ms = skew
    def validate(metadata, args):
        if metadata != expected:
            raise ValueError('Backpack server metadata differs from the selected checkpoint')
        if args.actions_per_inference != horizon or args.task_prompt != run_prompt:
            raise ValueError('Backpack client request contract mismatch')
    rise.validate_server_contract = validate


@contextlib.contextmanager
def install_h10_client(rise, horizon=10):
    import numpy as np
    from . import rtc_prefix as rtc
    original = rtc.PrefixActionBuffer
    class H10Buffer(original):
        def check_response(self, actions, result):
            with self.cv:
                if self.pending is None:
                    raise ValueError('RTC response has no pending request')
                request = self.pending['request']
                d, prefix = rtc.validate_request(request)
                if result.get('rtc_prefix') != {k:request[k] for k in ('request_id','generation','length')}:
                    raise ValueError('Stale RTC response')
                if np.asarray(actions).shape != (horizon,14) or not np.isfinite(actions).all():
                    raise ValueError('Expected finite actions matching selected horizon')
                if not np.allclose(actions[:d],prefix,atol=1e-6,rtol=0):
                    raise ValueError('Committed physical prefix changed')
                self.pending['response_checked'] = True
    rtc.PrefixActionBuffer = H10Buffer
    try:
        with rtc.install_client(rise) as buffer:
            yield buffer
    finally:
        rtc.PrefixActionBuffer = original


def main(argv=None):
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--rise-client',type=Path,required=True)
    parser.add_argument('--expected-contract',type=Path,required=True)
    args,forwarded=parser.parse_known_args(argv)
    if forwarded[:1]==['--']:forwarded=forwarded[1:]
    from .registry import ProjectRegistry
    from .paths import WorkspacePaths
    from .inference_session import InferenceSelection
    from .rise_logistics_client import _load_rise_client
    registry=ProjectRegistry(WorkspacePaths.discover())
    expected=json.loads(args.expected_contract.read_text())
    cfg=profile(registry,expected["model_id"])
    check_dependencies(registry,cfg)
    selection=InferenceSelection('backpack',expected['model_id']+'/'+expected['asset_id'],
                                 'rtc_prefix',expected['selection_contract_sha256'], tuple(expected.get('runtime_prompts', ())))
    validate_selection(registry,selection)
    if args.rise_client != external_path(registry, 'rise:examples/piper/pi05_3cam_real_robot_client.py'):
        raise ValueError('Unpinned external Piper client')
    if '--rollout-capture-dir' in forwarded:
        raise ValueError('Backpack test adapter does not record rollouts')
    rise=_load_rise_client(args.rise_client)
    robot=registry.load_profile('robots',registry.get_project('backpack').robot_profile).raw
    install_four_camera(rise,robot,expected)
    with install_h10_client(rise, expected["action_horizon"]):
        rise.main(forwarded)

if __name__=='__main__':main()
