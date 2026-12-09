# Cube head-only variants — 2026-11-06

Server: `root@8.160.160.64:1021`.
Root: `/mnt/data/xule/TATE/outputs/lerobot/local/`.

| Dataset | Real episodes | Ego episodes | Frames |
|---|---:|---:|---:|
| cube_1_basis_r20_head_only | 20 | 0 | 5419 |
| cube_1_expanded_fix_e50r20_bridge_pose_head_only | 20 | 50 | 17706 |
| cube_1_expanded_fix_r70_head_only | 70 | 0 | 18878 |

The requested `cube1_basis_r20` resolves to the existing server dataset
`cube_1_basis_r20`. Each variant uses its corresponding dataset without the
`_head_only` suffix as its parent.

All rows have `policy.image_mask = [true, false, false]` in head/left/right
order. Only real-domain masks change; ego already uses head-only inputs.
`training.arx_eef_policy.ArxEefInputs` masks and zeroes wrist tensors at model
input. Three video streams remain stored for loader compatibility, with video
hardlinks to avoid duplicating storage. Labels, sample order, splits, tasks,
state/action statistics and original datasets are unchanged.

Builder: `training/build_head_only_variants.py`. It refuses to overwrite output
directories, writes through a `.building` directory, verifies every persisted
column, compares parent checksums, checks metadata counts, and verifies video
identity. Each output contains `head_only_validation.json`.

Actual offline LeRobotDataset loading and video decoding passed for all three
outputs. First/last rows and the mixed dataset's ego-to-real boundary were
checked through ArxEefInputs: head images remain nonzero, both wrist tensors
are zero and their model masks are false. Results are stored in each output's
`head_only_loader_validation.json`.
