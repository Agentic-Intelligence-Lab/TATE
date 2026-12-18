# Evaluation and policy training

[English](evaluation.md) · [简体中文](evaluation-zh.md) · [TATE](../../README.md)

Evaluation and training are independent. The [processing workflow](workflow.md#transform) produces an evaluation manifest and a training dataset. For training, [install OpenPI and prepare the initial weights](setup.md).

<a id="evaluation"></a>

## Evaluate the transformation

Before processing, set `robot.holdout_ids` in the task YAML to robot episodes reserved for evaluation. Keep at least 20 other robot episodes for fitting and at least four in the holdout set. For paired discrepancy, add `pairs` as [ego episode ID, holdout robot episode ID] entries. Use actual corresponding demonstrations and distinct IDs on each side. Without pairs, evaluation reports the distribution metric only.

For example, if robot IDs 20–23 are reserved and the two pairs correspond, merge these fields into the task YAML. Keep the other robot settings.

```yaml
robot:
  holdout_ids: [20, 21, 22, 23]
pairs: [[0, 20], [1, 21]]
alignment:
  method: position_dtw
  sample_count: 200
  max_invalid_gap_s: 0.25
```

```bash
RUN=outputs/task-prepare
python -m evaluation.heldout "$RUN/evaluation.json" > "$RUN/metrics.json"
```

For the step-by-step run, set `RUN=outputs/run-steps`. Each of three seeded fits samples 20 robot demonstrations. In `metrics.json`, `candidate` summarizes pose-distribution MMD² against held-out robot demonstrations. `real_real` compares disjoint subsets of those demonstrations. Both include the mean and 5th/95th percentiles over 200 draws. With pairs, `dtw_mm_deg` reports mean translation discrepancy in millimetres and rotation discrepancy in degrees along the temporal alignment path. The raw baseline is included when source and target robot IDs and frame names match.

For paired comparisons, configure the following under `alignment` in the task YAML. To rerun only the evaluation, change these values in the generated `evaluation.json`.

| Parameter | Default | Effect |
| --- | --- | --- |
| `method` | `position_dtw` | Match positions by DTW, or use `normalized_time` to compare at equal relative times. |
| `sample_count` | 200 | Number of temporal samples per trajectory before comparison. |
| `dtw_window_ratio` | Unrestricted | Limit the DTW search band as a fraction of trajectory length. |
| `max_invalid_gap_s` | 0.25 | Maximum invalid gap, in seconds, allowed during interpolation. |

<a id="training"></a>

## Train a π0.5 policy

Train on the one-command dataset with the following defaults.

```bash
PER_GPU_BS=32 NUM_EPOCHS=10 bash scripts/train_arx_pi05_state.sh
```

Adjust `PER_GPU_BS` (batch size per GPU) and `NUM_EPOCHS` (training epochs). For the 4:2 example, also set `DATASET=task-e4r2` and `DATASET_ROOT=outputs/run-steps/local/task-e4r2`. Set `WEIGHTS` for the initial π0.5 checkpoint, `ASSETS` for normalization assets, and `CHECKPOINTS` for training outputs. Give different dataset mixes distinct dataset names so each gets its own normalization statistics.
