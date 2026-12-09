"""Timed grasp barrier shared by single-arm and bimanual execution."""
from __future__ import annotations

import time

import numpy as np

from deployment.eef_math import GRIPPER_CLOSED_RAW, gripper_feedback_state


class GraspWait:
    def __init__(self, enabled=False, seconds=0.5, replan=False, feedback_threshold=-2.6, feedback_comparison="gte"):
        if not np.isfinite(seconds) or not 0.05 <= seconds <= 5.0:
            raise ValueError("grasp wait must be between 0.05 and 5 seconds")
        gripper_feedback_state(0, feedback_threshold, feedback_comparison)
        self.feedback_threshold, self.feedback_comparison = feedback_threshold, feedback_comparison
        self.enabled = enabled
        self.seconds = seconds
        self.replan = replan
        self.replan_requested = False
        self.last_commands = {}
        self.pending_close = set()

    @classmethod
    def from_args(cls, args):
        return cls(getattr(args, "grasp_wait", False),
                   getattr(args, "grasp_wait_seconds", 0.5),
                   getattr(args, "grasp_wait_replan", False),
                   getattr(args, "gripper_feedback_threshold", -2.6),
                   getattr(args, "gripper_feedback_comparison", "gte"))

    def commit(self, targets):
        for side, (_, gripper) in targets.items():
            self.last_commands[side] = float(gripper)
            if gripper != GRIPPER_CLOSED_RAW:
                self.pending_close.discard(side)

    @staticmethod
    def hold(arms, targets):
        started = time.monotonic()
        for side, arm in arms.items():
            feedback = np.asarray(arm.get_joint_positions(), dtype=np.float64)
            if arm.fault is not None or feedback.shape != (7,) or not np.isfinite(feedback).all():
                raise RuntimeError(f"{side}-arm fault or invalid feedback during grasp wait")
            joints, gripper = targets[side]
            if not arm.set_joint_positions(joints, duration=0.0):
                raise RuntimeError(f"{side}-arm grasp hold command failed")
            if not arm.set_gripper_pos(float(gripper), duration=0.0):
                raise RuntimeError(f"{side}-arm grasp close command failed")
        if time.monotonic() - started > 0.25:
            raise RuntimeError("grasp hold command watchdog exceeded 250 ms")

    def before_step(self, arms, targets, feedback, should_cancel):
        """Hold measured joints BEFORE applying the closing step's pose target.

        True permits that pose target. False means interruption or an explicit
        request to discard the remaining chunk and infer again. Time alone
        does not confirm object contact or successful grasping.
        """
        self.replan_requested = False
        if not self.enabled:
            return True
        closing = []
        for side, (_, gripper) in targets.items():
            value = np.asarray(feedback[side], dtype=np.float64)
            if value.shape != (7,) or not np.isfinite(value).all():
                raise RuntimeError(f"invalid {side}-arm feedback before grasp wait")
            previous = self.last_commands.get(side)
            was_closed = (bool(gripper_feedback_state(value[6], self.feedback_threshold, self.feedback_comparison)) if previous is None
                          else previous == GRIPPER_CLOSED_RAW)
            if gripper == GRIPPER_CLOSED_RAW and (not was_closed or side in self.pending_close):
                closing.append(side)
        if not closing:
            return True
        # Capture once: neither arm may follow a drifting encoder reference.
        held = {
            side: (np.asarray(feedback[side][:6], dtype=np.float64).copy(),
                   GRIPPER_CLOSED_RAW if side in closing else
                   self.last_commands.get(side, float(np.clip(feedback[side][6], -3.4, 0.1))))
            for side in arms
        }
        if should_cancel():
            return False
        self.hold(arms, held)
        self.pending_close.update(closing)
        for side in closing:
            self.last_commands[side] = GRIPPER_CLOSED_RAW
        print(f"GRASP_WAIT_BEGIN sides={','.join(closing)} seconds={self.seconds:.3f}", flush=True)
        until = time.monotonic() + self.seconds
        while True:
            if should_cancel():
                print("GRASP_WAIT_INTERRUPTED", flush=True)
                return False
            remaining = until - time.monotonic()
            if remaining <= 0:
                break
            self.hold(arms, held)
            time.sleep(min(0.02, remaining))
        self.replan_requested = self.replan
        self.pending_close.difference_update(closing)
        print("GRASP_WAIT_END next=" + ("replan" if self.replan else "continue_chunk"), flush=True)
        return not self.replan_requested
