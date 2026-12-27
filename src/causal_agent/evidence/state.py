"""Evidence State representation.

Rule (§6 of plan.md):
Do NOT build a hypothesis-probability or multi-candidate scoring framework in v1.
Use a plain object with findings, warnings, unresolved, estimates, rejected_methods, and provenance.
"""

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class EvidenceItem:
    """An individual piece of structured evidence (finding, warning, or unresolved question)."""

    category: (
        str  # "srm" | "balance" | "primary_effect" | "guardrail" | "diagnostics" | "data_quality"
    )
    text: str
    measurement: Optional[Dict[str, Any]] = None
    level: str = "info"  # "info" | "warning" | "blocker"


@dataclass
class EstimateItem:
    """Estimated treatment effect with statistical rigor."""

    metric_name: str
    effect: float
    ci_low: float
    ci_high: float
    p_value: float
    is_stat_sig: bool
    relative_lift: Optional[float] = None
    design: str = "randomized_experiment"
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvidenceState:
    """The central evidence state tracking all measurements, warnings, and findings."""

    question: str
    design: str = "randomized_experiment"  # "randomized_experiment" | "panel" | "observational"
    findings: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    unresolved: List[str] = field(default_factory=list)
    estimates: List[Dict[str, Any]] = field(default_factory=list)
    rejected_methods: List[str] = field(default_factory=list)
    provenance: List[Dict[str, Any]] = field(default_factory=list)

    def add_finding(self, finding: str) -> None:
        """Add a positive finding backed by statistical runtime evidence."""
        if finding not in self.findings:
            self.findings.append(finding)

    def add_warning(self, warning: str) -> None:
        """Add a warning/risk item."""
        if warning not in self.warnings:
            self.warnings.append(warning)

    def add_unresolved(self, unresolved_item: str) -> None:
        """Add an unresolved question or investigation point."""
        if unresolved_item not in self.unresolved:
            self.unresolved.append(unresolved_item)

    def add_estimate(self, estimate: Dict[str, Any]) -> None:
        """Add structured effect estimate."""
        self.estimates.append(estimate)

    def add_rejected_method(self, method_with_reason: str) -> None:
        """Record why a specific estimator or method was discarded."""
        self.rejected_methods.append(method_with_reason)

    def add_provenance(self, record: Dict[str, Any]) -> None:
        """Append a provenance step."""
        self.provenance.append(record)

    def render_summary(self) -> str:
        """Render a clean text view of the evidence state (as shown in plan §6)."""
        lines = []
        if self.findings:
            lines.append("FINDINGS")
            for f in self.findings:
                lines.append(f"  [OK] {f}")
            lines.append("")

        if self.warnings:
            lines.append("WARNINGS")
            for w in self.warnings:
                lines.append(f"  [WARN] {w}")
            lines.append("")

        if self.unresolved:
            lines.append("UNRESOLVED")
            for u in self.unresolved:
                lines.append(f"  [?] {u}")
            lines.append("")

        return "\n".join(lines).strip()

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON."""
        return json.dumps(self.to_dict(), indent=indent)
