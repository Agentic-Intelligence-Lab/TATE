"""Workflow adapter interfaces; no real-hardware adapters are registered yet."""

from .base import WorkflowAdapter, WorkflowContext
from .registry import WorkflowRegistry

__all__ = ["WorkflowAdapter", "WorkflowContext", "WorkflowRegistry"]
