"""Adaptive One-Euro-style joint command filter; no rate/acceleration caps."""
import numpy as np

class JointFilter:
    def __init__(self,initial,now,min_cutoff_hz=3.,beta=.8,derivative_cutoff_hz=1.):
        self.value=np.array(initial,float).copy();self.raw=self.value.copy()
        self.derivative=np.zeros_like(self.value);self.at=float(now)
        self.min_cutoff=float(min_cutoff_hz);self.beta=float(beta);self.derivative_cutoff=float(derivative_cutoff_hz)

    @staticmethod
    def alpha(cutoff,dt):
        return 1/(1+1/(2*np.pi*np.asarray(cutoff)*dt))

    def update(self,raw,now):
        raw=np.asarray(raw,float)
        if raw.shape!=self.value.shape or not np.isfinite(raw).all():raise ValueError('Invalid joint filter input')
        dt=max(1e-6,float(now)-self.at)
        derivative=(raw-self.raw)/dt
        a=self.alpha(self.derivative_cutoff,dt)
        self.derivative=a*derivative+(1-a)*self.derivative
        cutoff=self.min_cutoff+self.beta*abs(self.derivative)
        a=self.alpha(cutoff,dt)
        self.value=a*raw+(1-a)*self.value
        self.raw=raw.copy();self.at=float(now)
        return self.value.copy()
