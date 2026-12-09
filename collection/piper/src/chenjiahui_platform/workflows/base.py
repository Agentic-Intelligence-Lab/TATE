from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class WorkflowContext:
    project_id: str
    mode_id: str
    run_dir: Path
    resolved_config: dict[str, Any]


class WorkflowAdapter(Protocol):
    """A narrow boundary implemented by reviewed collection/inference/RLT backends."""

    adapter_id: str

    def static_check(self, context: WorkflowContext) -> dict[str, Any]: ...

    def run(self, context: WorkflowContext) -> int: ...
