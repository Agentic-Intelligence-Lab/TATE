"""Unpaired, scene-free task-frame correction. No metric scale change."""
import numpy as np

def geometric_center(points):
    center=points.mean(axis=0)
    for _ in range(500):
        distances=np.linalg.norm(points-center,axis=-1)
        weights=1/np.maximum(distances,1e-9)
        updated=(points*weights[:,None]).sum(axis=0)/weights.sum()
        if np.linalg.norm(updated-center)<1e-11:return updated
        center=updated
    return center

def centers(trajectories):
    return np.array([geometric_center(trajectories[:,s]) for s in range(trajectories.shape[1])])

def task_frame(center,up):
    z=np.asarray(up,dtype=float);z=z/np.linalg.norm(z)
    x=center[60]-center[40];x=x-z*np.dot(x,z)
    span=np.linalg.norm(x)
    if span<.02:raise ValueError('Task direction unidentifiable: grasp-to-release horizontal span <2cm')
    x=x/span;y=np.cross(z,x)
    return np.column_stack([x,y,z]),float(span)

class TaskFrameCalibration:
    def fit(self,source,target,source_up=(0,0,1),target_up=(0,0,1)):
        self.source=centers(source);self.target=centers(target)
        fs,self.source_span=task_frame(self.source,source_up)
        ft,self.target_span=task_frame(self.target,target_up)
        self.rotation=ft@fs.T
        return self
    def predict(self,source,retention=1.,align=True):
        rotation=self.rotation if align else np.eye(3)
        return self.target+retention*((source-self.source)@rotation.T)
    def artifact(self):
        return dict(source_center=self.source.tolist(),target_center=self.target.tolist(),rotation=self.rotation.tolist(),source_span=self.source_span,target_span=self.target_span,scale=1.,primary_residual_retention=1.,center='geometric median',direction='grasp to release projected orthogonal to supplied gravity',limitation='task retargeting convention; no physical cross-camera registration inferred')
