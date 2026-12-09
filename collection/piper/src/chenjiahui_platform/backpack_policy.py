"""Four-camera H10 continual-learning policy with training-aligned RTC prefixes."""
import copy
import dataclasses
import threading
from .backpack_contract import PROMPT, ROLES, CONFIG_NAME


def build_policy(checkpoint_dir, device, config=None, *, runtime_prompt=PROMPT):
    import numpy as np
    import torch
    from openpi.training.config import get_config, AssetsConfig
    from openpi.policies.policy_config import create_trained_policy
    from openpi.shared.normalize import load
    from openpi.models.rtc import RTCConfig
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    contract = (config or {}).get('contract', dict(action_horizon=10, discrete_state_input=False, camera_roles=list(ROLES)))
    horizon = contract['action_horizon']
    norm_id = (config or {}).get('norm_id', 'piper_backpack_towel_v1')
    c = get_config(CONFIG_NAME)
    c = dataclasses.replace(c,
        model=dataclasses.replace(c.model, training_rtc=RTCConfig(enabled=True),
                                  action_horizon=horizon, discrete_state_input=contract['discrete_state_input']),
        data=dataclasses.replace(c.data, assets=AssetsConfig(
            assets_dir=str(checkpoint_dir / 'assets'), asset_id=norm_id)))
    assert c.model.pi05 and c.model.action_horizon == horizon
    assert c.model.discrete_state_input == contract['discrete_state_input']
    assert c.data.use_delta_joint_actions and not c.data.adapt_to_pi
    norm = load(checkpoint_dir / 'assets' / norm_id)
    policy = create_trained_policy(c, checkpoint_dir, norm_stats=norm, pytorch_device=device,
                                   default_prompt=runtime_prompt)
    # Eager sampling: the prefix is per-request mutable state and must not be captured by compile.
    model = policy._model
    model.sample_actions = PI0Pytorch.sample_actions.__get__(model)
    policy._sample_actions = model.sample_actions
    return BackpackPrefixPolicy(policy, horizon=horizon, roles=tuple(contract["camera_roles"]), runtime_prompt=runtime_prompt)


def raw_observation(observation, roles=ROLES, *, runtime_prompt=PROMPT):
    import numpy as np
    if set(observation['images']) != set(roles):
        raise ValueError('Backpack camera roles do not match selected model')
    state = np.asarray(observation['state'], dtype=np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError('Backpack state must be finite [14]')
    images = {}
    for role, key in zip(roles, ('cam_high', 'cam_left_wrist', 'cam_right_wrist', 'cam_low')):
        value = np.asarray(observation['images'][role])
        if value.ndim != 3 or value.shape[-1] != 3 or value.dtype != np.uint8:
            raise ValueError(f'{role} must be HWC uint8 RGB')
        images[key] = np.moveaxis(value, -1, 0).copy()
    return dict(state=state.copy(), images=images, prompt=runtime_prompt)


class BackpackPrefixPolicy:
    def __init__(self, policy, *, horizon=10, roles=ROLES, runtime_prompt=PROMPT):
        self.runtime_prompt = runtime_prompt
        self.horizon, self.roles = horizon, roles
        self.policy = policy
        self.lock = threading.Lock()
        self.prefix = None
        self.length = 0
        model = policy._model
        old_denoise = model.denoise_step
        original_sample = type(model).sample_actions
        def denoise(state, pad, cache, actions, timestep):
            if not self.length:
                return old_denoise(state, pad, cache, actions, timestep)
            clean = actions.clone()
            clean[:, :self.length] = self.prefix[:, :self.length]
            token_time = timestep[:, None].expand(-1, self.horizon).clone()
            token_time[:, :self.length] = 0
            velocity = old_denoise(state, pad, cache, clean, token_time)
            velocity[:, :self.length] = 0
            return velocity
        def sample(device, observation, **kwargs):
            actions = original_sample(model, device, observation, **kwargs)
            if self.length:
                actions = actions.clone()
                actions[:, :self.length] = self.prefix[:, :self.length]
            return actions
        model.denoise_step = denoise
        policy._sample_actions = sample

    def infer(self, observation):
        import numpy as np
        import torch
        from .rtc_prefix import validate_request
        request = observation.get('rtc_prefix_request')
        d, physical = validate_request(request)
        raw = raw_observation(observation, self.roles, runtime_prompt=self.runtime_prompt)
        with self.lock:
            try:
                self.length = d
                if d:
                    conditioned = copy.deepcopy(raw)
                    conditioned['actions'] = np.zeros((self.horizon, 14), dtype=np.float32)
                    conditioned['actions'][:d] = physical
                    # Exactly the training chain: absolute->delta joints, quantile norm, pad32.
                    transformed = self.policy._input_transform(conditioned)
                    normalized = transformed['actions']
                    if normalized.shape != (self.horizon, 32) or not np.isfinite(normalized).all():
                        raise ValueError('RTC normalized prefix mismatch')
                    self.prefix = torch.as_tensor(normalized, device=self.policy._pytorch_device)[None]
                output = self.policy.infer(raw)
                actions = np.asarray(output['actions'], dtype=np.float32)
                if actions.shape != (self.horizon, 14) or not np.isfinite(actions).all():
                    raise ValueError('Backpack output shape/finite check failed')
                if d:
                    if not np.allclose(actions[:d], physical, atol=2e-5, rtol=1e-5):
                        raise ValueError('RTC absolute prefix changed after delta/norm round trip')
                    actions[:d] = physical
                output['actions'] = actions
                output['rtc_prefix'] = {k:request[k] for k in ('request_id','generation','length')}
                return output
            finally:
                self.length = 0
                self.prefix = None
