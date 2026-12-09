"""Server-owned head-only variants for all cube_1103 and bowl_1103 recipes."""
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.build_head_only_variants import build

ROOT=Path('/mnt/data/xule/TATE')
WORK=ROOT/'outputs/head_only_1103'


def read(path):
    return json.loads(path.read_text())


def write(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n')
    tmp.replace(path)


def main():
    WORK.mkdir(parents=True,exist_ok=True)
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    lock=(WORK/'pipeline.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        sources={}
        for parent in [ROOT/'outputs/lerobot',ROOT/'outputs/lerobot/local']:
            if not parent.exists():
                continue
            for path in sorted(parent.iterdir()):
                if (not path.is_dir() or not path.name.startswith(('cube_1103_','bowl_1103_'))
                    or '_head_only' in path.name or path.name.endswith('.building')
                    or not (path/'dataset_manifest.json').exists()):
                    continue
                assert path.name not in sources, ('duplicate source',path)
                assert read(path/'dataset_manifest.json')['status']=='validated'
                sources[path.name]=path.resolve()
        assert len(sources)>=16,len(sources)
        write(WORK/'sources.json',{name:str(path) for name,path in sources.items()})
        summaries=[]
        reports=[]
        for name,source in sorted(sources.items()):
            write(WORK/'status.json',dict(state='running',stage='build_validate',dataset=name,completed=len(reports),total=len(sources),pid=os.getpid(),updated_at=time.time()))
            target=source.with_name(name+'_head_only')
            if target.exists():
                report=read(target/'head_only_validation.json')
                assert report['status']=='passed' and report['parent']==str(source)
            else:
                report=build(source)
            info=read(target/'meta/info.json')
            assert report['changed_mask_rows']==report['counts']['real']['frames']
            assert info['arx_eef']['camera_ablation']['image_mask']==[True,False,False]
            summaries.append(dict(dataset=str(target),episodes=report['episodes'],frames=report['frames'],counts=report['counts']))
            reports.append(report)
            write(WORK/'datasets_summary.json',summaries)
            write(WORK/'validation.json',dict(status='running',datasets=reports))
        write(WORK/'validation.json',dict(status='passed',datasets=reports))
        write(WORK/'status.json',dict(state='running',stage='loader_validation',datasets=len(summaries),pid=os.getpid(),updated_at=time.time()))
        env=dict(os.environ,HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        subprocess.run([str(ROOT/'thirdparty/openpi/.venv/bin/python'),'-u','scripts/validate_head_only_loader.py','--work-dir',str(WORK)],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,check=True)
        loader=read(WORK/'loader_validation.json')
        assert loader['status']=='passed' and len(loader['datasets'])==len(summaries)
        lines=['# cube_1103 与 bowl_1103 全部 head_only 数据集','',
               '范围：两个任务各七种校正数据配方，以及 e50r50_none 对照。每个源数据集追加 `_head_only`。','',
               '所有帧（真机与 ego）均为 `policy.image_mask=[true,false,false]`，顺序为 head/left/right。通过 LeRobot 视频加载及 ArxEefInputs 模型输入转换验证：头部图像非零，左右腕部图像张量全零，腕部模型 mask 为 false。','',
               '数据集保留三路视频以兼容既有加载器；可用时使用硬链接。样本、状态/动作、相机 mask 以外的数据列、任务文本、划分和归一化统计均与各自源数据集一致。','',
               '| 数据集 | 真机 | ego | 帧数 |','|---|---:|---:|---:|']
        for s in summaries:
            lines.append(f"| {Path(s['dataset']).name} | {s['counts']['real']['episodes']} | {s['counts']['ego']['episodes']} | {s['frames']} |")
        lines+=['','生成位置与各自源数据集同级，本次为 `/mnt/data/xule/TATE/outputs/lerobot/local/`。','',
                '每个数据集含 `head_only_validation.json` 与 `head_only_loader_validation.json`；汇总检查记录保存在 `outputs/head_only_1103/`。','']
        (WORK/'report.md').write_text('\n'.join(lines))
        write(WORK/'status.json',dict(state='complete',datasets=len(summaries),loader_validation='passed',finished_at=time.time()))
        print('COMPLETE',len(summaries),'datasets',flush=True)
    except Exception:
        write(WORK/'status.json',dict(state='failed',traceback=traceback.format_exc(),finished_at=time.time()))
        raise


if __name__=='__main__':
    main()
