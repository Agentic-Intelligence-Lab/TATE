"""Detached TCP-target recalibration, preserving the validated flange experiment."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import time
import traceback
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
from correction.piper_tcp import flange_to_tcp,tool_config,validate_tool_transform
from scripts import piper_cube_bridge as b

OLD=b.ROOT/'outputs/piper_cube_1106'
NEW=b.ROOT/'outputs/piper_cube_1106_tcp145'


def main():
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    NEW.mkdir(parents=True,exist_ok=True)
    lock=(NEW/'pipeline.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    b.WORK=NEW;b.REFERENCE_POINT='grasp_center_tcp'
    b.POSE_SEMANTICS='Piper grasp-center TCP, recorded flange local +z 0.145 m, orientation axes unchanged'
    b.TOOL_CONFIG=tool_config()
    def status(state,**kw):b.write(NEW/'pipeline_status.json',dict(state=state,pid=os.getpid(),updated_at=time.time(),**kw))
    try:
        status('running',stage='reference_conversion')
        validation=validate_tool_transform();b.write(NEW/'tool_transform.json',b.TOOL_CONFIG)
        b.write(NEW/'tool_transform_validation.json',validation)
        for name in ['source_audit.json','piper_protocol_audit.json']:
            shutil.copy2(OLD/name,NEW/name)
        # Expensive immutable ego reconstruction is reused, not old corrected ego.
        link=NEW/'preprocess'
        if link.exists():assert link.resolve()==(OLD/'preprocess').resolve()
        else:link.symlink_to(OLD/'preprocess',target_is_directory=True)
        geo=b.read(OLD/'geometry.json');deltas=[];checks=[]
        for rec in geo['records']:
            if rec['domain']!='piper':continue
            oldpath=Path(rec['native_path']);assert b.sha(Path(rec['source_path']))==rec['source_sha256']
            z=np.load(oldpath);flange=z['pose_xyzw'];pose=flange_to_tcp(flange)
            table=pq.read_table(rec['source_path'])
            recorded=np.asarray(table['observation.ee_pose'].to_pylist(),float)[:,6:12]
            np.testing.assert_allclose(flange[:,:3],recorded[:,:3],atol=1e-13)
            np.testing.assert_allclose(Rotation.from_quat(flange[:,3:]).as_matrix(),Rotation.from_euler('xyz',recorded[:,3:]).as_matrix(),atol=1e-12)
            assert np.array_equal(pose[:,3:],flange[:,3:])
            np.testing.assert_allclose(flange_to_tcp(pose,inverse=True),flange,atol=1e-13)
            # Independently check against scipy and full homogeneous right multiply.
            rot=Rotation.from_quat(flange[:,3:]).as_matrix()
            H=np.tile(np.eye(4),(len(pose),1,1));H[:,:3,:3]=rot;H[:,:3,3]=flange[:,:3]
            expected=H@np.asarray(b.TOOL_CONFIG['T_tcp_in_recorded_eef'])
            np.testing.assert_allclose(pose[:,:3],expected[:,:3,3],atol=1e-13)
            row=b.pack(rec['episode'],z['times'],pose,z['valid'],z['gripper_binary'],b.FRAME)
            path=NEW/'piper_native'/oldpath.name;path.parent.mkdir(exist_ok=True)
            np.savez_compressed(path,times=z['times'],pose_xyzw=pose,flange_pose_xyzw=flange,valid=z['valid'],gripper_binary=z['gripper_binary'],gripper_width_m=z['gripper_width_m'],phase=row['phase'],gridt=row['gridt'],p=row['p'],r=row['r'],reference_point=np.array(b.REFERENCE_POINT),tool_offset_m=np.array([0.,0.,.145]))
            rec.update(native_path=str(path),reference_point=b.REFERENCE_POINT,original_flange_native=str(oldpath),original_flange_sha256=b.sha(oldpath),tcp_native_sha256=b.sha(path),tool_transform_sha256=b.sha(NEW/'tool_transform.json'))
            delta=pose[:,:3]-flange[:,:3];deltas.extend(np.linalg.norm(delta,axis=1).tolist())
            checks.append(dict(episode=rec['episode'],frames=len(pose),max_matrix_error_m=float(np.max(abs(pose[:,:3]-expected[:,:3,3])))))
        assert len(checks)==100
        geo.update(piper_reference_point=b.REFERENCE_POINT,tool_transform=b.TOOL_CONFIG)
        b.write(NEW/'geometry.json',geo)
        b.write(NEW/'reference_conversion_validation.json',dict(status='passed',episodes=len(checks),frames=len(deltas),translation_norm_m=[min(deltas),max(deltas)],orientation_unchanged=True,homogeneous_right_multiply_verified=True,records=checks))
        status('running',stage='refit_and_evaluate')
        b.fit()
        before=b.read(OLD/'split.json');after=b.read(NEW/'split.json');assert before==after
        b.write(NEW/'split_identity_validation.json',dict(status='passed',same_real_train_and_holdout_ids=True,same_original_ego_ids=True,old_split_sha256=b.sha(OLD/'split.json'),new_split_sha256=b.sha(NEW/'split.json')))
        result=b.read(NEW/'results.json');assert result['corrected_ego']==120 and result['healthy_piper']==100
        # Make the change of reference point unmistakable in the report.
        report=NEW/'report.md';text=report.read_text()
        note='\n本次工具变换：T_base_tcp = T_base_flange @ Trans(0,0,0.145 m)，沿每帧法兰局部 +z，姿态轴不变。145 mm 来自用户实测。先转换 100 条原生真机轨迹再相位归一化，使用原始 ego 重拟合；样本划分与旧实验完全一致。旧模型及旧 cotrain 数据集保持为 flange 版本。详细检查见 reference_conversion_validation.json 和 split_identity_validation.json。\n'
        report.write_text(text.replace('\n\n', '\n'+note+'\n',1))
        b.write(NEW/'run_provenance.json',dict(tool_module_sha256=b.sha(b.ROOT/'correction/piper_tcp.py'),runner_sha256=b.sha(Path(__file__)),base_script_sha256=b.sha(b.ROOT/'scripts/piper_cube_bridge.py'),source_work=str(OLD),target_work=str(NEW),original_split_sha256=b.sha(OLD/'split.json')))
        status('complete',corrected_ego=result['corrected_ego'],healthy_piper=result['healthy_piper'],primary_model=str(NEW/'tray_normalized/r50/model.json'),tool_offset_m=.145)
        print('TCP145 COMPLETE',flush=True)
    except Exception:
        status('failed',traceback=traceback.format_exc());raise


if __name__=='__main__':main()
