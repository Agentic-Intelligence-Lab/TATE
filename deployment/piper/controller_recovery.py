"""Bounded observation after one measured-pose hold; no fault-clear commands."""
import time
from recovery import ReplanRequired
from target_diagnostics import safe_snapshot

def recover_rejection(hardware,target,config,active,emit,on_send,target_id,origin):
    if not active():return False
    emit('controller_recovery_started',target_id=target_id,origin=origin,
         snapshot=safe_snapshot(hardware,target))
    # Retire the rejected target/ongoing paired motion using the existing hold.
    # This is a request only; NORMAL feedback below is required before replanning.
    on_send();hardware.hold();hold_wall=time.time()
    emit('controller_recovery_hold',target_id=target_id,message='One measured-pose hold requested; acceptance not assumed')
    deadline=time.monotonic()+config['limits'].get('controller_recovery_timeout_s',2.)
    stable_since=None;last_codes=None
    while active():
        hardware.observe(allow_target_rejected=True)
        controllers=getattr(hardware,'controllers',{'right':hardware})
        codes={side:h.last_status_code for side,h in controllers.items()}
        fresh=hardware.last_feedback_time>hold_wall
        if codes!=last_codes:
            emit('controller_recovery_status',target_id=target_id,codes=codes,fresh_after_hold=fresh)
            last_codes=codes
        now=time.monotonic()
        if fresh and all(code==0 for code in codes.values()):
            stable_since=stable_since or now
            if now-stable_since>=.1:
                emit('controller_recovery_ready',target_id=target_id,snapshot=safe_snapshot(hardware,target))
                raise ReplanRequired('0x04 recovered after measured-pose hold; discard remaining targets and re-infer')
        else:stable_since=None
        if now>=deadline:
            emit('controller_recovery_failed',target_id=target_id,codes=codes,
                 snapshot=safe_snapshot(hardware,target))
            raise RuntimeError('Controller 0x04 did not recover to stable NORMAL after measured-pose hold; stopped without clearing faults or sending more policy targets')
        time.sleep(.01)
    emit('controller_recovery_cancelled',target_id=target_id)
    return False
