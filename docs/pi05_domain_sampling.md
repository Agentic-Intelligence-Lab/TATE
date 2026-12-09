# Pi0.5 ego / 真机采样比例实验

`training/train_arx_eef_pytorch.py` 新增：

- `--real-sampling-ratio P`：真机帧的目标采样概率，0 ≤ P ≤ 1；不传则保留 OpenPI 原来的均匀帧采样。
- `--seed N`：训练及采样种子，默认 42。

不需要重建混合数据集。采样器读取 LeRobot `hf_dataset` 的 `policy.domain` 列（0=ego，1=real），不解码视频，不根据文件名或 episode 排序猜测来源。域内均匀按帧、有放回采样：真机每帧权重 P/N_real，ego 每帧权重 (1-P)/N_ego。比例是长期期望，每个 batch 不保证精确配额。

DDP 所有 rank 用相同种子生成全局索引流，然后按 rank 分片；不同 rank 可能抽到同一个样本，这是有放回抽样的正常现象。每次 loader 内部重新遍历都会更新种子，避免无限 loader 重复相同序列。每轮抽样长度按完整 global batch 向下取整。Global batch 必须能整除 GPU 数量。

## 已核实的数据

2026-10-25，读取用户指定服务器 `/mnt/data/xule/TATE/outputs/lerobot/local/` 下的 `cotrain_provenance.json`：

| 数据集后缀 | ego 帧 | 真机帧 | 自然真机比例 |
|---|---:|---:|---:|
| redcube_random_main_e50r20_tate_nodropout_train | 14866 | 7324 | 33.0059% |
| redcube_random_main_e100r20_tate_nodropout_train | 29646 | 7324 | 19.8107% |

e100 的一条 ego 源演示被切成两个有效片段，所以 100 条演示输出 101 个 ego episodes。训练的采样单位是 action chunk 的起始帧，不能用 20/120 代替真实比例。

固定 epochs 时，增加 ego 会降低真机在梯度中的占比，但真机的绝对遍历次数大致不变，同时增加 optimizer steps。仅凭目前结果不能断定性能下降就是采样比例引起的。

## 推荐对照设计

先统一 global batch、训练步数、初始权重、评测任务和初始条件；每组至少运行 3 个种子。

1. e50 与 e100 都用 P=7324/22190≈0.3300586，固定相同训练步数，比较增加 ego 的影响。
2. e100 固定数据、步数和 normalization，比较 P=0.1981066、0.3300586、0.5、0.75。
3. 保留不传比例参数的原始均匀无放回基线。P=自然比例的有放回对照可区分抽样机制与比例的影响。
4. 可增加同一步数的 r20 基线，或在混合数据上 P=1（后者仍使用混合数据的 normalization，不等价于原始 r20 训练）。

若要沿用 e50 的原始 2 epochs 训练预算，令 STEPS=2*(22190//GLOBAL_BS)。例如 global batch=32 时为 1386 步。对 e100 也用同样步数，不再按其数据量计算 2 epochs。

同一数据集的比例扫描复用原 normalization，无需为每个 P 重算。跨 e50/e100 比较时，各自生成的 normalization 也是变量；严格对照应在固定参考数据上生成一次并复用同一 stats。不要在实验中同时切换采样比例与 normalization 策略。

固定 S 步、global batch B 时，期望真机抽样数为 S*B*P，每个真机帧的平均曝光次数为 S*B*P/N_real。增大 P 也会增加真机重复曝光，需用独立评测判断是否过拟合。

## 训练命令

在原有环境变量、GPU 检查、normalization 步骤后，将训练部分替换为：

```bash
export DATASET=arx_eef_redcube_random_main_e100r20_tate_nodropout_train
export DATASET_ROOT="$TATE_ROOT/outputs/lerobot/local/$DATASET"
REAL_RATIO=0.5
SEED=42
STEPS=$((2 * (22190 / GLOBAL_BS)))
EXP_NAME="cube_random_e100r20_p${REAL_RATIO}_s${SEED}_steps${STEPS}"

"$OPENPI_ROOT/.venv/bin/torchrun" \
  --standalone --nnodes=1 --nproc_per_node="$GPU_COUNT" \
  "$TATE_ROOT/training/train_arx_eef_pytorch.py" \
  --repo-id "local/$DATASET" --dataset-root "$DATASET_ROOT" \
  --model pi05 --pytorch-weight-path "$WEIGHTS" \
  --assets-base-dir "$ASSETS" --checkpoint-base-dir "$CHECKPOINTS" \
  --batch-size "$GLOBAL_BS" --num-workers 4 \
  --num-train-steps "$STEPS" \
  --real-sampling-ratio "$REAL_RATIO" --seed "$SEED" \
  --log-interval 10 --exp-name "$EXP_NAME" --wandb
```

注意应先设置正确的 DATASET 再生成其 normalization stats。`--num-train-steps` 覆盖 `--epochs`。实验名称记录比例、种子和步数，便于区分 W&B runs；采样计数与目标比例也会打印到训练日志。

这里只修改本地训练入口，新增独立适配模块，不修改第三方 OpenPI。部署时同步 `training/domain_sampling.py` 和 `training/train_arx_eef_pytorch.py`。2026-10-25 已按用户要求同步到服务器，原入口备份在 `outputs/code_backups/domain_sampling_20261025T071947Z/`；未启动全量微调。新旧入口使用原命令参数生成的配置一致，未指定比例时不会导入自定义采样器。采样器不保存 checkpoint 中的迭代位置；resume 会重新开始采样随机流，不保证与未中断训练逐样本一致。比例研究应从相同初始权重启动独立新实验。
