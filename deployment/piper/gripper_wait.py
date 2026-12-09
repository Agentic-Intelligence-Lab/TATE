"""Interruptible dwell after successful open/close transitions; no pose commands."""
import time


class GripperWait:
    def __init__(self, hardware, enabled, emit):
        self.hardware=hardware
        self.enabled=enabled
        self.emit=emit
        self.previous=None

    def send(self, target, active):
        if not active():return False
        widths=target['gripper_m']
        closed=target.get('gripper_closed')
        desired=(closed if isinstance(closed,dict) else {'right':closed}) if closed is not None else ({side:width==0 for side,width in widths.items()} if isinstance(widths,dict) else {'right':widths==0})
        if self.enabled and self.previous is None:
            measured=self.hardware.observe()
            self.previous=({'left':bool(measured[7]),'right':bool(measured[15])}
                           if len(measured)==16 else {'right':bool(measured[7])})
        changed=[side for side in desired if self.previous is not None and desired[side]!=self.previous[side]]
        self.hardware.send_gripper(target)
        self.previous=desired
        if not self.enabled or not changed:return True
        begun=time.monotonic()
        self.emit('gripper_wait',phase='started',seconds=.5,sides=changed,closed=desired)
        while time.monotonic()-begun<.5:
            if not active():
                self.emit('gripper_wait',phase='interrupted',sides=changed)
                return False
            # Retain controller-fault and stale-feedback checks during the dwell.
            self.hardware.observe()
            time.sleep(min(.01,max(0.,.5-(time.monotonic()-begun))))
        self.emit('gripper_wait',phase='finished',sides=changed,elapsed_s=time.monotonic()-begun)
        return active()
