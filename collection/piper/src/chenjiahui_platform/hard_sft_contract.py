"""Explicit c0002 experiment contracts, separate from legacy hard-package SFT."""
from copy import deepcopy

GLOBAL_PROMPT = 'Make the shipping label visible, then move the hard parcel onto the conveyor.'
FLIP_PROMPT = 'Turn the hard parcel until its shipping label is visible.'
PLACE_PROMPT = 'Move the hard parcel onto the conveyor.'
NORM_ID = 'hard_c0002_head_threeway_train_v1'
NORM_SHA = 'f8e823abf2ca110fd71f148a2a796911519e6b3bed0d3a82f17d1ebfdb225a00'
DETECTOR_SHA = '1e522e79998071e52cd658cec9279611863b83df53c20d51c15d98d734e871a5'
SOFT_BIDIR = 'soft_c0003_stage15_bidir_h20'
SOFT_499_BIDIR = 'soft_c0003_499_stage15_bidir_h20'
SOFT_BIDIR_SCHEMES = (SOFT_BIDIR, SOFT_499_BIDIR)
SOFT_FLIP_PROMPT = 'Turn the soft package until its shipping label is visible.'
SOFT_MOVE_PROMPT = 'Move the soft package onto the conveyor belt.'
DYNAMIC_SCHEMES = ('stage_prompt', *SOFT_BIDIR_SCHEMES)
MODELS = {
    'pi05_soft_c0003_499_stage15_bidir_h20_rtc': (SOFT_499_BIDIR, 20, 'soft_c0003_499_head_stage15_bidir_h20_rtc_sft_v3'),
    'pi05_soft_c0003_stage15_bidir_h20_rtc': (SOFT_BIDIR, 20, 'soft_c0003_head_stage15_bidir_h20_rtc_sft_v2'),
    'pi05_hard_overlay_rtc_replay40_v4_h20': ('overlay_rtc_replay40_v4_h20', 20, 'hard_h20_rtc_replay40_v4'),
    'pi05_hard_overlay_rtc_replay20_v3_h20': ('overlay_rtc_replay20_v3_h20', 20, 'hard_h20_rtc_replay20_v3'),
    'pi05_hard_overlay_rtc_replay20_h20': ('overlay_rtc_replay20_h20', 20, 'hard_h20_rtc_replay20_v2'),
    'pi05_hard_overlay_rtc_latest1000_h20': ('overlay_rtc_latest1000_h20', 20, 'hard_latest1000_h20_overlay_rtc_v1'),
    'pi05_hard_c0002_baseline_h50': ('baseline', 50, 'hard_3cam_baseline_v2'),
    'pi05_hard_c0002_overlay_h50': ('overlay', 50, 'hard_3cam_overlay_v2'),
    'pi05_hard_c0002_stage_prompt_h50': ('stage_prompt', 50, 'hard_3cam_stage_prompt_v2'),
    'pi05_hard_c0002_baseline_h30': ('baseline_h30', 30, 'hard_3cam_h30_sft_v1'),
    'pi05_hard_c0002_overlay_h20': ('overlay_h20', 20, 'hard_3cam_h20_overlay_sft_v1'),
    'pi05_hard_c0002_overlay_rtc_h20': ('overlay_rtc_h20', 20, 'hard_3cam_h20_overlay_rtc_v1'),
    'pi05_soft_c0002_overlay_h20': ('soft_overlay_h20', 20, 'soft_3cam_h20_overlay_sft_v1'),
}
PERCEPTION = dict(
    detector='yolo26n', detector_sha256=DETECTOR_SHA,
    weights='checkpoints/logistics/detectors/yolo26n_hard_1e522e799980/model.pt',
    python='runs/logistics/detector_latency_20260908_v1/venv/bin/python',
    imgsz=640, conf=.25, iou=.7, precision='FP32', switch_conf=.5,
    consecutive_frames=3, phase_latched=True, reset='new_rollout_client',
    parcel_rgb=[20,80,255], label_rgb=[210,210,0], line_width=2,
    text_overlay=False, camera='head', processing='each_new_coordinator_head_frame',
)

SOFT_PROMPT = 'Grasp and flip the soft package so that its shipping label faces upward, then push the label-up package onto the conveyor belt.'
SOFT_NORM_ID = 'soft_3cam_h20_overlay_sft_v1_train_h20'
SOFT_NORM_SHA = 'ad99000e39a538c8ad170db233867b84db6a674b5c71d6f881e1f4a54460412a'
SOFT_DETECTOR_SHA = 'aeb56d71ffbbff8140334a2aac02b6735958d9d1f8d5b03d959898db9b073549'
LATEST1000_NORM_ID = 'hard_latest1000_h20_overlay_rtc_v1_all1000_train_h20'
LATEST1000_NORM_SHA = 'e0b2028d7771d2534f9b3ef8945a204d7515d6f9d1220a2f4dbfe295b503d569'
RTC_SCHEMES = (*SOFT_BIDIR_SCHEMES, 'overlay_rtc_replay40_v4_h20', 'overlay_rtc_replay20_v3_h20', 'overlay_rtc_h20', 'overlay_rtc_replay20_h20', 'overlay_rtc_latest1000_h20')
OVERLAY_SCHEMES = (*SOFT_BIDIR_SCHEMES, 'overlay_rtc_replay40_v4_h20', 'overlay_rtc_replay20_v3_h20', 'overlay_rtc_replay20_h20', 'overlay_rtc_latest1000_h20', 'overlay', 'overlay_h20', 'overlay_rtc_h20', 'soft_overlay_h20')

def norm_for(scheme):
    if scheme == SOFT_499_BIDIR:
        return 'soft_c0003_499_head_stage15_bidir_h20_rtc_train_v3', 'c84c6380a2e04a54befc2798d9932d44881ff966ec7038d764da210381a79bd8'
    if scheme == SOFT_BIDIR:
        return 'soft_c0003_head_stage15_bidir_h20_rtc_train_v2', '02eb9d553ab00230e1ac7d51479eb80c6cad421c620bc895d4d7ebc8f53cbf07'
    if scheme == 'overlay_rtc_latest1000_h20':
        return LATEST1000_NORM_ID, LATEST1000_NORM_SHA
    return (SOFT_NORM_ID, SOFT_NORM_SHA) if scheme == 'soft_overlay_h20' else (NORM_ID, NORM_SHA)

def prompt_for(scheme):
    if scheme in SOFT_BIDIR_SCHEMES: return SOFT_FLIP_PROMPT
    return SOFT_PROMPT if scheme == 'soft_overlay_h20' else FLIP_PROMPT if scheme == 'stage_prompt' else GLOBAL_PROMPT

def strategy_for(model_id):
    spec = experiment(model_id)
    return 'rtc_prefix' if spec and spec[0] in RTC_SCHEMES else 'legacy'

def rtc_prefix_for(scheme):
    return dict(mode='clean_prefix', horizon=20, max_prefix=8, clean_time=0.0,
                prefix_source='committed_action_queue', replacement='unblended_suffix',
                on_prefix_exhausted='hold_until_response') if scheme in RTC_SCHEMES else None

def experiment(model_id):
    return MODELS.get(model_id)

def experiment_task_matches(asset):
    """Accept only the exact imported c0002 task/input contract, never arbitrary prompts.

    This reconciles experiment prompts with the hard-package task category. It
    does not approve lifecycle, start pose, runtime bindings, or robot execution.
    """
    spec = experiment(asset.model_id)
    if spec is None or asset.project_id != 'logistics':
        return False
    scheme, horizon, _ = spec
    norm_id, norm_sha = norm_for(scheme)
    if asset.task_type_id != ('soft_package' if scheme in ('soft_overlay_h20', *SOFT_BIDIR_SCHEMES) else 'hard_package'):
        return False
    contract = asset.raw.get('contract')
    norm = asset.raw.get('normalization')
    if not isinstance(contract, dict) or not isinstance(norm, dict):
        return False
    return bool(
        asset.model_family == 'pi05_base'
        and asset.task_prompt == prompt_for(scheme)
        and norm.get('id') == norm_id
        and norm.get('sha256') == norm_sha
        and asset.norm_sha256 == norm_sha
        and contract.get('experiment_scheme') == scheme
        and contract.get('action_horizon') == horizon
        and contract.get('camera_roles') == ['head', 'left_wrist', 'right_wrist']
        and asset.raw.get('perception') == perception_for(scheme)
        and contract.get('rtc_prefix') == rtc_prefix_for(scheme)
    )

def perception_for(scheme):
    if scheme not in (*OVERLAY_SCHEMES, 'stage_prompt'): return None
    result = {**deepcopy(PERCEPTION), 'scheme': scheme}
    if scheme == 'soft_overlay_h20':
        result.update(detector_sha256=SOFT_DETECTOR_SHA, weights='checkpoints/logistics/detectors/yolo26n_soft_aeb56d71ffbb/model.pt')
    if scheme in SOFT_BIDIR_SCHEMES:
        result.update(detector_sha256='0a9361256418d7e902fdce15fe18e77a93800f807e3eb1bb82ee5a7d11c62229',
            weights='checkpoints/logistics/detectors/yolo26n_soft_c0003_0a9361256418/model.pt',
            consecutive_frames=15, visible_frames=15, absent_frames=15, phase_latched=False,
            bidirectional=True, initial_task_index=1, duplicate_frames_ignored=True, frame_gap_resets_streaks=True)
    return result

def allowed_prompts(scheme):
    if scheme in SOFT_BIDIR_SCHEMES: return (SOFT_FLIP_PROMPT, SOFT_MOVE_PROMPT)
    if scheme == 'stage_prompt': return (FLIP_PROMPT, PLACE_PROMPT)
    return (prompt_for(scheme),)

def repack_for(scheme, legacy_repack):
    result = deepcopy(legacy_repack)
    if scheme != 'legacy': result['prompt'] = 'prompt'
    return result

class PhaseGate:
    def __init__(self):
        self.last_frame = None
        self.streak = 0
        self.placing = False

    def update(self, frame_id, objects):
        if self.last_frame is not None and frame_id <= self.last_frame:
            raise ValueError('Duplicate or out-of-order perception frame')
        if self.last_frame is not None and frame_id != self.last_frame + 1:
            self.streak = 0
        visible = any(o['class_id'] == 1 and o['confidence'] >= .5 for o in objects)
        self.streak = self.streak + 1 if visible else 0
        self.placing |= self.streak >= 3
        self.last_frame = frame_id
        return PLACE_PROMPT if self.placing else FLIP_PROMPT
