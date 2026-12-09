from __future__ import annotations

from .base import WorkflowAdapter


class WorkflowRegistry:
    """In-memory adapter registry kept separate from the GUI."""

    def __init__(self) -> None:
        self._adapters: dict[str, WorkflowAdapter] = {}

    def register(self, adapter: WorkflowAdapter) -> None:
        if adapter.adapter_id in self._adapters:
            raise ValueError(f"Workflow adapter already registered: {adapter.adapter_id}")
        self._adapters[adapter.adapter_id] = adapter

    def get(self, adapter_id: str) -> WorkflowAdapter:
        try:
            return self._adapters[adapter_id]
        except KeyError as exc:
            raise KeyError(f"Workflow adapter is not registered: {adapter_id}") from exc

    def ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._adapters))
