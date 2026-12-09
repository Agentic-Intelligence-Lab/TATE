"""Detached three-task SceneBridge, exact requested recipes and validation."""
import concurrent.futures,fcntl,json,os,signal,subprocess,time,traceback
from pathlib import Path

ROOT=Path('/mnt/data/xule/TATE');BASE=ROOT/'outputs/scenebridge_1106'
DATA=ROOT.parent/'Data_TATE_1103';OUT=ROOT/'outputs/lerobot/local'
COTRAIN=ROOT/'outputs/cotrain_1106';PY='/mnt/data/envs/lifego/bin/python'
TRAIN=str(ROOT/'thirdparty/openpi/.venv/bin/python');TASKS=['cube','bowl','hanging']


def read(path):return json.loads(path.read_text())


def write(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)


def status(task,**data):
    write(BASE/task/'pipeline_status.json',dict(updated_at=time.time(),supervisor_pid=os.getpid(),**data))


def stage(task,name,command):
    work=BASE/task;checkpoint=work/(name+'_complete.json')
    if checkpoint.exists():return
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1')
    with (work/(name+'.log')).open('a') as log:
        log.write(f'\nSTART {time.time()}\n');log.flush()
        p=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        status(task,state='running',stage=name,pid=p.pid)
        code=p.wait()
    if code:raise RuntimeError(f'{task}: {name} exited {code}; see {work/(name+".log")}')
    write(checkpoint,dict(command=command,returncode=code,finished_at=time.time()))


def wait_for(task,kind):
    deadline=time.time()+18*3600
    while True:
        path=BASE/task/('pairing.json' if kind=='audit' else 'preprocess_status.json')
        if path.exists():
            if kind=='audit':return
            state=read(path)
            if state['state']=='complete':return
            if state['state']=='failed':raise RuntimeError(f'{task} GPU preprocessing failed')
        if time.time()>deadline:raise TimeoutError((task,kind))
        time.sleep(15)


def run(task):
    work=BASE/task;work.mkdir(parents=True,exist_ok=True);ct=COTRAIN/task;ct.mkdir(parents=True,exist_ok=True)
    try:
        old=read(work/'pipeline_status.json') if (work/'pipeline_status.json').exists() else {}
        if old.get('state')=='complete':return
        status(task,state='waiting',stage='audit');wait_for(task,'audit')
        stage(task,'geometry',[PY,'-u','scripts/extract_scenebridge_1103.py','--tasks',task,'--output-base',str(BASE),'--source',str(DATA/(task+'_1106')),'--pairs','120'])
        scenes=read(work/'scene_audit.json');real=read(work/'real_audit.json')
        assert all(r['healthy'] for r in scenes),[r['episode'] for r in scenes if not r['healthy']]
        assert all(r['phase_ok'] for r in real),[r for r in real if not r['phase_ok']]
        status(task,state='waiting',stage='preprocess');wait_for(task,'preprocess')
        assert len(list((work/'preprocess').glob('*/artifacts/eef/*/episode_*/eef_raw.json')))==120
        stage(task,'calibration_evaluation',[PY,'-u','scripts/run_scenebridge_1103.py','--task',task,'--output-base',str(BASE),'--pairs','120','--seed','1106'])
        stage(task,'independent_validation',[PY,'-u','scripts/validate_scenebridge_1103.py','--tasks',task,'--output-base',str(BASE)])
        stage(task,'grasp_evaluation',[PY,'-u','scripts/evaluate_1103_grasp_points.py','--tasks',task,'--root',str(BASE),'--output-dir',str(work/'grasp_r50')])
        stage(task,'cotrain_build',[PY,'-u','training/build_1103_cotrain_recipes.py','--tasks',task,'--batch-label','1106','--source',str(DATA/(task+'_1106')),'--calibration-base',str(BASE),'--work-dir',str(ct),'--pairs','120','--naming-order','er','--output-root',str(OUT),'--allow-partial','--resume'])
        stage(task,'cotrain_validation',[PY,'-u','scripts/verify_1103_cotrain_recipes.py','--work-dir',str(ct),'--calibration-base',str(BASE),'--expected-datasets','0'])
        stage(task,'base_loader_validation',[TRAIN,'-u','scripts/smoke_1103_cotrain_loader.py','--work-dir',str(ct)])
        base=read(ct/'datasets_summary.json');available={Path(r['dataset']).name for r in base};prefix=task+'_1106'
        blocked=read(ct/'status.json')['blocked_recipes']
        none=[]
        if prefix+'_e50r50' in available:
            stage(task,'none_build',[PY,'-u','training/build_e50r50_none.py','--datasets',prefix,'--output-root',str(OUT),'--work-dir',str(ct/'none'),'--reference-order','er'])
            none=read(ct/'none/datasets_summary.json')
        else:blocked.append(dict(recipe='e50r50_none',reason='e50r50 reference unavailable'))
        parents=[OUT/(prefix+'_'+suffix) for suffix in ['e50r50','e0r100'] if prefix+'_'+suffix in available]
        heads=[]
        if parents:
            # Build each independently so restarts can skip already verified variants.
            for parent in parents:
                target=parent.with_name(parent.name+'_head_only')
                if not target.exists():stage(task,'build_'+parent.name+'_head_only',[PY,'-u','training/build_head_only_variants.py',str(parent)])
                r=read(target/'head_only_validation.json');assert r['status']=='passed'
                heads.append(dict(dataset=str(target),episodes=r['episodes'],frames=r['frames'],counts=r['counts']))
            hw=ct/'head_only';hw.mkdir(exist_ok=True);write(hw/'datasets_summary.json',heads)
            stage(task,'head_only_loader_validation',[TRAIN,'-u','scripts/validate_head_only_loader.py','--work-dir',str(hw)])
        write(ct/'all_datasets_summary.json',base+none+heads)
        state='complete' if not blocked and len(base+none+heads)==10 else 'needs_attention'
        status(task,state=state,stage='finished',datasets=len(base+none+heads),blocked_recipes=blocked,finished_at=time.time())
        print(task,'FINISHED',state,len(base+none+heads),flush=True)
    except Exception:
        status(task,state='failed',traceback=traceback.format_exc(),finished_at=time.time());print(task,'FAILED',traceback.format_exc(),flush=True)


def report():
    statuses={task:read(BASE/task/'pipeline_status.json') for task in TASKS}
    write(BASE/'pipeline_summary.json',statuses)
    if not all(s['state']=='complete' for s in statuses.values()):return
    lines=['# 1106 单臂任务校正与数据集报告','',
           '任务：cube_1106、bowl_1106、hanging_1106。每个任务原始 120 条真机 + 120 条 ego；真实录制的左腕已面向工作区。右臂位置与姿态分别使用默认 SceneBridge，种子 1106，嵌套采样 25/50/75 条真机。数据集的 ego 统一使用 r50 校正。','',
           'cube 相邻 pair 91 的录制顺序反转：原始 episode 182 是 ego、183 是真机；已根据关节运动与视频核实，并在 pairing.json 中显式记录。其余配对保持原始顺序。','',
           '## r50 DTW 轨迹评估','',
           '| 任务 | 集合 | N | 位置：前→后 (mm) | 姿态：前→后 (°) |','|---|---|---:|---:|---:|']
    for task in TASKS:
        for r in read(BASE/task/'results.json')['runs']:
            if r['real_count']==50 and r['cohort'] in ['all_pairs','holdout']:
                lines.append(f"| {task} | {r['cohort']} | {r['n']} | {r['before_pos_mm']:.2f} → {r['after_pos_mm']:.2f} | {r['before_rot_deg']:.2f} → {r['after_rot_deg']:.2f} |")
    lines+=['','仓库评估：原生时间均匀重采样 200 点；位置 DTW 累积欧氏距离除以平均有效输入长度，姿态为沿位置 DTW 路径的 SO(3) 平均夹角。all_pairs 包括拟合真机；holdout 排除拟合真机，源域 ego 为 transductive。','',
            '## r50 抓取点评估','',
            '各自首次 open→close 原生帧的 TCP 直接误差，不做 DTW。闭合信号是抓取时刻代理。','',
            '| 任务 | 集合 | N | 位置：前→后 (mm) | 姿态：前→后 (°) | 校正后位置 P90 (mm) |','|---|---|---:|---:|---:|---:|']
    for task in TASKS:
        for r in read(BASE/task/'grasp_r50/results.json')['runs']:
            if r['cohort'] in ['all_pairs','holdout'] and r['close_number']==1:
                lines.append(f"| {task} | {r['cohort']} | {r['n']} | {r['before_pos_mm_mean']:.2f} → {r['after_pos_mm_mean']:.2f} | {r['before_rot_deg_mean']:.2f} → {r['after_rot_deg_mean']:.2f} | {r['after_pos_mm_p90']:.2f} |")
    lines+=['','## 有效样本与校验','',
            '| 任务 | 校正 ego | 事件修复 | 全帧健康 ego（导出池） | 全帧健康真机（导出池） |','|---|---:|---:|---:|---:|']
    for task in TASKS:
        r=read(BASE/task/'results.json');selection=read(COTRAIN/task/(task+'_selection.json'))
        lines.append(f"| {task} | {r['ego_corrected']} | {r['grasp_event_repaired']} | {selection['healthy_ego']} | {selection['healthy_real']} |")
    lines+=['','校正评估仅排除已有健康检查判无效的轨迹；导出池进一步要求所有帧有效、无修复事件。修复（若有）只使用自身 ego 开度，不使用配对真机。所有模型/导出文件校验、DTW 路径独立重算、数据集逐帧标签与元数据/视频检查、实际训练加载检查均通过。','',
            '## 数据集','',f'服务器目录：`{OUT}`。每个数据集 100 条，单一 train split、无相机 dropout；正常版本 ego 仅头部输入，真机三路输入；head_only 的两类域均仅头部输入，并通过模型侧腕部图像全零验证。none 对照与 e50r50 使用相同样本。','',
            '| 数据集 | ego | 真机 | 帧数 |','|---|---:|---:|---:|']
    summaries=[]
    for task in TASKS:
        for s in read(COTRAIN/task/'all_datasets_summary.json'):
            summaries.append(s);lines.append(f"| {Path(s['dataset']).name} | {s['counts']['ego']['episodes']} | {s['counts']['real']['episodes']} | {s['frames']} |")
    write(BASE/'all_datasets_summary.json',summaries)
    lines+=['','## 全部 25/50/75 结果','', '| 任务 | 真机校正条数 | 集合 | N | 位置：前→后 (mm) | 姿态：前→后 (°) |','|---|---:|---|---:|---:|---:|']
    for task in TASKS:
        for r in read(BASE/task/'results.json')['runs']:
            lines.append(f"| {task} | {r['real_count']} | {r['cohort']} | {r['n']} | {r['before_pos_mm']:.2f} → {r['after_pos_mm']:.2f} | {r['before_rot_deg']:.2f} → {r['after_rot_deg']:.2f} |")
    (BASE/'report.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    BASE.mkdir(exist_ok=True);COTRAIN.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True);signal.signal(signal.SIGHUP,signal.SIG_IGN)
    lock=(BASE/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(run,TASKS))
    report()
