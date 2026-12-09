"""Causal, repeatable 15-frame shipping-label gate; no robot control."""
from dataclasses import dataclass
import math

FULL_PROMPT = 'Grasp and flip the soft package so that its shipping label faces upward, then push the label-up package onto the conveyor belt.'
FLIP_PROMPT = 'Turn the soft package until its shipping label is visible.'
MOVE_PROMPT = 'Move the soft package onto the conveyor belt.'
PROMPTS = (FULL_PROMPT, FLIP_PROMPT, MOVE_PROMPT)

def label_visible(objects):
    return any(o['class_id'] == 1 and math.isfinite(float(o['confidence']))
               and .5 <= float(o['confidence']) <= 1. for o in objects)

@dataclass
class PhaseGate:
    task_index: int = 1
    visible_streak: int = 0
    absent_streak: int = 0
    last_frame_index: int | None = None
    switch_frame: int | None = None
    transition_count: int = 0

    def reset(self):
        self.task_index = 1
        self.visible_streak = self.absent_streak = self.transition_count = 0
        self.last_frame_index = self.switch_frame = None

    def update(self, frame_index, objects):
        if type(frame_index) is not int or frame_index < 0:
            raise ValueError('frame_index must be a nonnegative integer')
        if self.last_frame_index is not None:
            if frame_index < self.last_frame_index:
                raise ValueError('Out-of-order frame; reset at episode boundary')
            if frame_index == self.last_frame_index:
                return self.task_index
            if frame_index != self.last_frame_index + 1:
                self.visible_streak = self.absent_streak = 0
        self.last_frame_index = frame_index
        visible = label_visible(objects)
        self.visible_streak = self.visible_streak + 1 if visible else 0
        self.absent_streak = 0 if visible else self.absent_streak + 1
        target = self.task_index
        if self.task_index == 1 and self.visible_streak >= 15:
            target = 2
        elif self.task_index == 2 and self.absent_streak >= 15:
            target = 1
        if target != self.task_index:
            self.task_index = target
            self.switch_frame = frame_index
            self.transition_count += 1
        return self.task_index
