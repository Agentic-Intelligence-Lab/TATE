"""H20 training-aligned clean-prefix inference and committed-command scheduling.

The shared RISE sources and Torch/Transformers installation remain unchanged.
All runtime adaptations are scoped to the owned model/client process.
"""
from collections import deque
import contextlib
import copy
import threading
import time

HORIZON = 20
MAX_PREFIX = 8


def validate_request(request):
    import numpy as np
    if not isinstance(request, dict) or set(request) != {'request_id', 'generation', 'length', 'actions'}:
        raise ValueError('RTC prefix request fields mismatch')
    for key in ('request_id', 'generation', 'length'):
        if type(request[key]) is not int or request[key] < 0:
            raise ValueError('RTC request counters must be nonnegative integers')
    d = request['length']
    if d > MAX_PREFIX:
        raise ValueError('RTC prefix length exceeds the trained range 0..8')
    a = np.asarray(request['actions'], dtype=np.float32)
    if d == 0 and a.size == 0: a = a.reshape(0, 14)
    if a.shape != (d, 14) or not np.isfinite(a).all():
        raise ValueError('RTC prefix must be finite [d,14] physical commands')
    return d, a


def install_tokenwise_adarms():
    from transformers.models.gemma.modeling_gemma import GemmaRMSNorm
    if getattr(GemmaRMSNorm, '_cjh_rtc_prefix', False): return
    original = GemmaRMSNorm.forward
    def forward(self, x, cond=None):
        if cond is None or cond.ndim != 3: return original(self, x, cond)
        if self.dense is None or x.ndim != 3 or cond.shape[:2] != x.shape[:2] or cond.shape[-1] != self.cond_dim:
            raise ValueError('Tokenwise adaRMS shape mismatch')
        scale, shift, gate = self.dense(cond).chunk(3, dim=-1)
        output = self._norm(x) * (1 + scale.float()) + shift.float()
        return output.to(x.dtype), gate.to(x.dtype)
    GemmaRMSNorm.forward = forward
    GemmaRMSNorm._cjh_rtc_prefix = True


class PrefixPolicy:
    """Use the trained t=0 prefix at every Euler evaluation, with exact normalization."""
    def __init__(self, policy):
        import torch
        from openpi_value.models_pytorch.pi0_pytorch import create_sinusoidal_pos_embedding
        self.policy = policy
        self.model = model = policy._model
        if not model.pi05 or model.config.action_horizon != 20 or model.config.action_dim != 32 or policy.cfg_scale != 1:
            raise ValueError('Clean-prefix inference requires pi05 H20/A32 without CFG')
        if getattr(model, 'with_value_head', False):
            raise ValueError('Clean-prefix deployment is for action-only SFT')
        from openpi_value import transforms
        # The stock inference loader deliberately removes actions from its first
        # repack. Restore that one training field only for prefix normalization;
        # preserve all later robot, quantile-normalization and padding transforms.
        repack = copy.deepcopy(policy.transforms[0].structure)
        repack['actions'] = 'action'
        self.prefix_transform = transforms.compose([
            transforms.RepackTransform(repack), *policy.transforms[1:]])
        self.lock = threading.Lock()
        self.prefix = None
        self.length = 0
        install_tokenwise_adarms()
        old_embed = model.embed_suffix
        old_denoise = model.denoise_step
        # Explicit eager callable avoids compiling a mutable per-request prefix.
        original_sample = type(model).sample_actions

        def embed(state, actions, timestep):
            if timestep.ndim != 2: return old_embed(state, actions, timestep)
            if timestep.shape != actions.shape[:2]: raise ValueError('Tokenwise time/action mismatch')
            emb = create_sinusoidal_pos_embedding(timestep.reshape(-1), model.action_in_proj.out_features,
                    min_period=4e-3, max_period=4.0, device=timestep.device).to(timestep.dtype)
            emb = emb.reshape(*timestep.shape, -1)
            cond = torch.nn.functional.silu(model.time_mlp_in(emb))
            cond = torch.nn.functional.silu(model.time_mlp_out(cond))
            action_emb = model.action_in_proj(actions)
            pad = torch.ones(actions.shape[:2], dtype=torch.bool, device=actions.device)
            att = torch.tensor([1]+[0]*19, dtype=action_emb.dtype, device=actions.device)[None].expand(actions.shape[0], -1)
            return action_emb, pad, att, cond

        def denoise(state, pad, cache, actions, timestep):
            if self.length == 0: return old_denoise(state, pad, cache, actions, timestep)
            d = self.length
            clean = actions.clone(); clean[:, :d] = self.prefix[:, :d]
            token_time = timestep[:, None].expand(-1, HORIZON).clone(); token_time[:, :d] = 0
            velocity = old_denoise(state, pad, cache, clean, token_time)
            velocity[:, :d] = 0
            return velocity

        def sample(device, observation, **kwargs):
            result = original_sample(model, device, observation, **kwargs)
            if self.length:
                result = result.clone(); result[:, :self.length] = self.prefix[:, :self.length]
            return result
        model.embed_suffix = embed
        model.denoise_step = denoise
        policy._sample_actions = sample

    def infer(self, observation, request):
        import numpy as np
        import torch
        d, physical = validate_request(request)
        with self.lock:
            try:
                self.length = d
                if d:
                    raw = dict(observation)
                    for role, image in raw.pop('images').items(): raw['observation.images.'+role] = image
                    raw['observation.state'] = raw['state']
                    actions = np.zeros((HORIZON, 14), dtype=np.float32); actions[:d] = physical
                    raw['action'] = actions
                    transformed = self.prefix_transform(raw)
                    normalized = np.asarray(transformed['actions'])
                    if normalized.shape != (20, 32) or not np.isfinite(normalized).all():
                        raise ValueError('RTC prefix normalization mismatch')
                    self.prefix = torch.as_tensor(normalized, device=self.policy._pytorch_device, dtype=torch.float32)[None]
                result = dict(self.policy.infer(copy.deepcopy(observation)))
                output = np.asarray(result['actions'], dtype=np.float32)
                if output.shape != (20,14) or not np.isfinite(output).all(): raise ValueError('RTC output mismatch')
                # The conditioned commands are immutable across normalizer roundoff.
                if d:
                    if not np.allclose(output[:d], physical, atol=1e-5, rtol=1e-5):
                        raise ValueError('RTC denormalized prefix mismatch')
                    output[:d] = physical
                result['actions'] = output
                result['rtc_prefix'] = {k:request[k] for k in ('request_id','generation','length')}
                return result
            finally:
                self.prefix = None; self.length = 0


class PrefixActionBuffer:
    """At most d committed commands run while inference is in flight; no blending."""
    def __init__(self, *args, **kwargs):
        self.cv = threading.Condition(threading.RLock())
        self.queue = deque()
        self.pending = None
        self.inflight = None
        self.projector = None
        self.generation = 0
        self.request_id = 0
        self.sent = 0

    def begin(self):
        import numpy as np
        with self.cv:
            if not self.cv.wait_for(lambda:self.inflight is None, timeout=.25):
                raise RuntimeError('RTC waiting for selected command acknowledgement')
            if self.pending is not None: raise RuntimeError('RTC request already pending')
            d = min(MAX_PREFIX, len(self.queue))
            if d and self.projector is None: raise RuntimeError('Live command projection is not ready')
            items = list(self.queue)
            for i in range(d): items[i] = self.projector(items[i])
            self.queue = deque(items)
            prefix = np.asarray(items[:d], dtype=np.float32).reshape(d,14)
            self.request_id += 1
            request = dict(request_id=self.request_id, generation=self.generation, length=d, actions=prefix.tolist())
            self.pending = dict(request=request, consumed=0, sent_start=self.sent, response_checked=False)
            return request

    def cancel(self):
        with self.cv:
            self.pending = None; self.queue.clear(); self.cv.notify_all()

    def check_response(self, actions, result):
        import numpy as np
        with self.cv:
            if self.pending is None: raise ValueError('RTC response has no pending request')
            r = self.pending['request']; d, prefix = validate_request(r)
            if result.get('rtc_prefix') != {k:r[k] for k in ('request_id','generation','length')}:
                raise ValueError('Stale or mismatched RTC response')
            if np.asarray(actions).shape != (20,14) or not np.isfinite(actions).all(): raise ValueError('RTC action shape')
            if not np.allclose(actions[:d], prefix, atol=1e-6, rtol=0): raise ValueError('RTC committed prefix changed')
            self.pending['response_checked'] = True

    def integrate_new_chunk(self, actions_chunk, max_k=8, min_m=8):
        import numpy as np
        with self.cv:
            if not self.cv.wait_for(lambda:self.inflight is None, timeout=.25):
                raise RuntimeError('RTC response waiting for final send acknowledgement')
            p = self.pending
            if p is None or not p['response_checked']: raise RuntimeError('RTC response not validated')
            d = p['request']['length']; k = p['consumed']
            if k > d or self.sent-p['sent_start'] != k: raise RuntimeError('RTC actual-send counter mismatch')
            # Unsent committed commands are followed by the newly inferred suffix.
            self.queue = deque(np.asarray(a, dtype=np.float32).copy() for a in actions_chunk[k:])
            self.generation += 1; self.pending = None; self.cv.notify_all()
            print(f'RTC_PREFIX_COMMIT generation={self.generation} prefix={d} actual_sent={k} remaining={len(self.queue)}', flush=True)

    def pop_next_action(self):
        import numpy as np
        with self.cv:
            if self.inflight is not None: raise RuntimeError('RTC command not acknowledged')
            if not self.queue: return None
            if self.pending and self.pending['consumed'] >= self.pending['request']['length']: return None
            value = np.asarray(self.queue.popleft(), dtype=np.float32).copy()
            self.inflight = value.copy()
            return value

    def prepare_command(self, command):
        import numpy as np
        with self.cv:
            if self.inflight is None: raise RuntimeError('RTC command was not selected')
            if self.pending and not np.allclose(command, self.inflight, atol=1e-6, rtol=0):
                raise RuntimeError('Live projection changed an already committed RTC prefix')
            self.inflight = np.asarray(command,dtype=np.float32).copy()

    def acknowledge(self, command):
        import numpy as np
        with self.cv:
            if self.inflight is None or not np.allclose(command,self.inflight,atol=1e-6,rtol=0):
                raise RuntimeError('RTC actual command acknowledgement mismatch')
            self.sent += 1
            if self.pending: self.pending['consumed'] += 1
            self.inflight = None; self.cv.notify_all()

    def remaining(self):
        with self.cv: return len(self.queue)


@contextlib.contextmanager
def install_client(rise):
    """Adapt the reviewed worker; camera health, robot limits and stop paths stay active."""
    import numpy as np
    original = {name:getattr(rise,name) for name in ('StreamActionBuffer','AsyncInferenceWorker','prepare_action_command','send_action_with_timestamps')}
    buffer = PrefixActionBuffer()
    rise.StreamActionBuffer = lambda *args,**kwargs: buffer
    class Worker(original['AsyncInferenceWorker']):
        def __init__(self, **kwargs):
            request_chunk = kwargs['request_chunk']
            capture_observation = kwargs['capture_observation']
            self.prefix_request = None
            def capture():
                # Commit before taking the observation, so command index zero
                # corresponds to the observation used to predict this chunk.
                if self.prefix_request is not None and buffer.pending is not None:
                    buffer.cancel()  # Prior observation validation failed before transport.
                self.prefix_request = buffer.begin()
                try: return capture_observation()
                except BaseException:
                    buffer.cancel(); self.prefix_request = None
                    raise
            kwargs['capture_observation'] = capture
            def request(client, observation, max_latency):
                req = self.prefix_request
                if req is None: raise rise.FatalInferenceError('RTC observation has no committed prefix')
                try:
                    obs = dict(observation); obs['rtc_prefix_request'] = req
                    actions,result,latency = request_chunk(client,obs,max_latency)
                    buffer.check_response(actions,result)
                    return actions,result,latency
                except BaseException as exc:
                    buffer.cancel()
                    raise rise.FatalInferenceError(f'RTC prefix request failed: {exc}') from exc
            kwargs['request_chunk'] = request
            super().__init__(**kwargs)
    def project(state, action, **kwargs):
        if kwargs.get('max_joint_delta') != 0 or kwargs.get('max_gripper_delta') != 0:
            raise ValueError('RTC prefix requires the reviewed zero additional slew-limit settings')
        output = original['prepare_action_command'](state,action,**kwargs)
        frozen_state = np.asarray(state).copy(); frozen_args = copy.deepcopy(kwargs)
        with buffer.cv:
            buffer.projector = lambda a:original['prepare_action_command'](frozen_state,a,**frozen_args)
            buffer.prepare_command(output)
        return output
    def send(sender,payload,coordinator,**kwargs):
        result = original['send_action_with_timestamps'](sender,payload,coordinator,**kwargs)
        buffer.acknowledge(rise.to_numpy(payload))
        return result
    rise.AsyncInferenceWorker = Worker
    rise.prepare_action_command = project
    rise.send_action_with_timestamps = send
    try: yield buffer
    finally:
        for name,value in original.items(): setattr(rise,name,value)
