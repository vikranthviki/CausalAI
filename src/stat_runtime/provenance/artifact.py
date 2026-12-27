"""Provenance tracking and audit trace generation.

Rule (§0, §3, §5 of plan.md):
Produces a reproducible trace of how the agent investigated data, tools called,
raw measurements obtained, and rationale for decisions.
"""

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


@dataclass
class ToolExecutionRecord:
    """Record of a statistical tool execution in the runtime."""

    tool_name: str
    arguments: Dict[str, Any]
    output: Dict[str, Any]
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    duration_ms: float = 0.0


@dataclass
class ProvenanceArtifact:
    """Audit artifact capturing full provenance and reproducibility trace."""

    question: str
    design_type: str
    experiment_id: Optional[str] = None
    table_name: Optional[str] = None
    tools_executed: List[ToolExecutionRecord] = field(default_factory=list)
    dataset_summary: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    notes: List[str] = field(default_factory=list)

    def record_tool_call(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        output: Dict[str, Any],
        duration_ms: float = 0.0,
    ) -> None:
        """Record an executed statistical runtime tool call."""
        record = ToolExecutionRecord(
            tool_name=tool_name,
            arguments=arguments,
            output=output,
            duration_ms=duration_ms,
        )
        self.tools_executed.append(record)

    def to_dict(self) -> Dict[str, Any]:
        """Convert provenance artifact to structured dictionary."""
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """Serialize provenance artifact to formatted JSON."""
        return json.dumps(self.to_dict(), indent=indent)
