# TATE Piper 自定义任务采集

主机：ps@192.168.2.106；入口：/home/ps/Documents/tate_collection。
配置界面为英文 Qt 大字体；沿用原三相机采集、回看、接受/删除/失败处理。

## 当前格式与参考

2026-11-04 只读审阅 qijun@192.168.2.181 的
/home/qijun/ARX5_beta/arx_data_station/lerobot_writer.py、recorder.py，以及实际数据
/home/qijun/replay/recordings/cola1103/meta/info.json 和 Parquet schema。
参考采集器使用 LeRobot 0.6.1，实际格式为 v3.0。检查时 8090 未监听，未启动服务。

本次新增代码将 Piper 的最终训练输出对齐为 LeRobot v3.0：

```text
<保存根目录>/task_<摘要>/lerobot/
├── meta/info.json                     # codebase_version=v3.0
├── meta/tasks.parquet
├── meta/stats.json
├── meta/episodes/chunk-000/file-000.parquet
├── data/chunk-000/file-000.parquet
├── videos/observation.images.head/chunk-000/file-000.mp4
├── videos/observation.images.left/chunk-000/file-000.mp4
├── videos/observation.images.right/chunk-000/file-000.mp4
└── tate_export.json                   # 采集来源、转换规则、依赖摘要
```

状态/action 均为 float32[14]，顺序为左臂六关节、左夹爪、右臂六关节、右夹爪。
关节字段名与参考一致：left_joint_1…6、left_gripper、right_joint_1…6、right_gripper。
相机为 head/left/right，640×480；H.264、yuv420p、30 FPS、GOP 30、CRF 23、veryfast。
帧表仅保留 observation.state、action 及标准 timestamp/frame_index/episode_index/index/task_index。
Prompt 写入任务表，episode 索引和统计由官方 LeRobot v3 writer 生成。

机器人如实标为 piper；关节 rad、夹爪 m。ARX 夹爪原始值不是 Piper 夹爪宽度，
不把硬件数值强行转换成 ARX，也不将 Piper 伪装为 arx5_2025_bimanual。
action 对应下一观测状态，最后 action 重复最后 state，与参考录制器保持同一规则。
最终视频和 timestamp 使用参考采集器的固定 30 FPS 时间轴；原真实采样时间、末行
原 action、额外 EE pose 等仍完整保留在原始采集目录，不覆盖。

## 使用

等设备空闲、主从遥操作正常后，由操作者运行：

```bash
cd ~/Documents/tate_collection
./tate gui
```

正常 GUI 入口启用“Open Recording Window”按钮；打开入口本身不会连接设备。
填写 task name、prompt、save directory，点击“Save Settings & Preview Path”，
界面分别显示最终 v3 训练数据目录与原始采集目录。会记住上次保存的输入。
点击“Open Recording Window”后在原窗口录制/回看/接受，结束后正常关闭原窗口。
**关闭原录制窗口后才开始导出 v3；必须等待配置界面显示导出完成，再使用 lerobot/。**
录制或导出期间不能关闭配置窗口。失败则显示日志路径，原始数据仍保留。

纯开发界面可显式使用 `TATE_ALLOW_HARDWARE=0 ./tate gui` 禁用设备入口。
采集器只记录从臂，不负责建立主从遥操作。

不连接设备的配置命令：

```bash
./tate configure --task-name '杯子放置' \
  --prompt 'Place the cup on the shelf.' \
  --save-dir '/home/ps/Documents/my_datasets'
```

返回 dataset_path（最终 v3）和 capture_dataset_path（原始 v2.1）。
配置名、Prompt、路径或格式版本变化会产生新任务目录，不混写旧数据。
保存根目录需为绝对路径，不能有 .. 或符号链接，也不能位于原 chenjiahui 项目内。

旧任务原始数据可由操作者在空闲时显式导出，不需要再次打开设备：

```bash
./tate export --workspace '/home/ps/Documents/tate_datasets/task_<摘要>'
```

该命令执行视频解码、重编码和磁盘操作，当前尚未运行。只操作我们自己的任务目录。

## 保留数据、依赖与限制

- 原始数据仍在 data/task_<摘要>/datasets/captures/hard_package/capture_c0001/demonstrations。
- 失败流、DAgger 流分别导出至 lerobot_normal_failures、lerobot_dagger、lerobot_dagger_failures。
  隔离流不自动纳入训练输出。复核日志留在原始目录。
- 导出日志在 runs/export_v3/<时间>/；任务与运行快照在 projects/、runs/。
- 导出只读复用 ps 已有 /home/ps/miniconda3/envs/evorl/bin/python 与
  /home/ps/Documents/Evo-RL/src/lerobot（0.4.4，CODEBASE_VERSION=v3.0）。
  不安装包或修改环境，运行时核对已审阅 writer/utils/encoder/stats 文件摘要。
- 官方 writer 管理全部文件布局/任务表/episode 索引/统计；在导出子进程中设置参考编码参数。
  此子进程没有相机、CAN 或机械臂接口，离线运行，不上传数据。
- 源文件摘要没变时复用已有导出；变化时全量重建到暂存目录，成功后替换最终目录。
  因此大数据集重导出会耗时，并需要额外磁盘空间。旧导出保留为 lerobot.backup-*。
- 已有窗口与进程未重启；新逻辑需空闲后重新打开程序才生效。
- 原 chenjiahui、RISE、qijun 代码/数据及共享环境均未修改。
- 原采集后端继续使用同一个全局硬件锁、进程冲突检查、依赖摘要和 CAN 身份映射。

**本次 v3 改动只审阅/修改代码，没有运行测试、导出或真实采集。**
此前 artifacts/online_test_20261104 的记录只证明旧 v2.1 静止采集（121 帧）、
回看、续采及硬件锁通过，不代表新增 v3 导出已验收。用户后来已确认可以遥操作。
本次参考证据在 artifacts/format_reference_20261104/。
