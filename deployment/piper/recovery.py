"""Bounded rejection handling, independent of robot and model libraries."""
import time

class TargetRejected(RuntimeError):
    """Only Piper TARGET_POS_EXCEEDS_LIMIT (0x04), not arbitrary faults."""

class RecoveryExhausted(RuntimeError):
    pass

class ReplanRequired(TargetRejected):
    """Controller recovered; discard this chunk and infer from fresh inputs."""

class RetryBudget:
    def __init__(self, maximum=5):
        if type(maximum) is not int or not 0 <= maximum <= 5:
            raise ValueError('Reinference limit must be an integer from 0 to 5')
        self.maximum=maximum
        self.used=0

    def finish_chunk(self, reached):
        if reached:
            self.used=0
            return None
        if self.used>=self.maximum:
            raise RecoveryExhausted(
                f'No executable target after the original inference and {self.maximum} extra reinferences; session stopped')
        self.used+=1
        return self.used


def execute_chunk(actions, steps, decode, track, active, pace, emit):
    """Rejected/guarded targets do not count as completed action steps.

    Search the whole predicted chunk for up to ``steps`` reached targets.
    None means interrupted by pause/stop; zero means all candidates failed.
    Only TargetRejected and decode ValueError are recoverable here.
    """
    reached=0
    for index,action in enumerate(actions):
        if not active():return None
        begun=time.monotonic()
        try:
            target=decode(action)
        except ValueError as exc:
            emit('target_skipped',index=index,source='software_guard',message=str(exc))
        else:
            try:
                if not track(target):return None
            except ReplanRequired as exc:
                emit('target_skipped',index=index,source='controller_0x04',discard_chunk=True,message=str(exc))
                raise
            except TargetRejected as exc:
                emit('target_skipped',index=index,source='controller_0x04',message=str(exc))
            else:
                reached+=1
        pace(begun)
        if not active():return None
        if reached>=steps:break
    return reached


def prepare_candidate(infer, decode, active, emit, maximum=5):
    """Find a guarded preview candidate, without any command/track callback.

    infer() must capture fresh inputs on every call. Return None on stop.
    These guards do not establish firmware acceptance or IK reachability.
    """
    budget=RetryBudget(maximum)
    while active():
        observed,actions=infer()
        if not active():return None
        for index,action in enumerate(actions):
            if not active():return None
            try:
                target=decode(action,observed)
            except ValueError as exc:
                emit('target_skipped',phase='preparing',index=index,
                     source='software_guard',message=str(exc))
                continue
            return observed,index,target
        attempt=budget.finish_chunk(0)
        emit('reinference',phase='preparing',attempt=attempt,maximum=budget.maximum,
             message=f'Prepare: no guarded candidate; fresh inference {attempt}/{budget.maximum}')
    return None
