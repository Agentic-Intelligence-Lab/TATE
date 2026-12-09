"""Per-load inference instructions; immutable training manifests stay authoritative."""
from .errors import ConfigError
from .hard_sft_contract import experiment, DYNAMIC_SCHEMES, allowed_prompts


def defaults(model_id, training_prompt):
    spec = experiment(model_id)
    return allowed_prompts(spec[0]) if spec and spec[0] in DYNAMIC_SCHEMES else (training_prompt,)


def validate(prompts, *, count=None):
    if not isinstance(prompts, (tuple, list)) or len(prompts) not in (0, 1, 2):
        raise ConfigError("提示词必须是文本列表")
    if count is not None and len(prompts) != count:
        raise ConfigError(f"当前模型需要 {count} 条提示词")
    if any(not isinstance(p, str) or not p.strip() or len(p) > 2000 or
           any(ord(c) < 32 and c not in '\n\t' for c in p) for p in prompts):
        raise ConfigError("每条提示词需为 1–2000 字，不能只含空白或控制字符")
    return tuple(p.strip() for p in prompts)


def resolve(model_id, training_prompt, overrides=()):
    original = defaults(model_id, training_prompt)
    values = validate(overrides)
    return validate(values, count=len(original)) if values else original


def metadata(base, overrides):
    values = validate(overrides)
    if not values:
        return dict(base)
    values = resolve(base['model_id'], base['canonical_prompt'], values)
    return {**base, 'training_prompt': base['canonical_prompt'],
            'canonical_prompt': values[0], 'runtime_prompts': list(values)}
