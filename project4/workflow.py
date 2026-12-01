"""Compatibility imports for the renamed orchestrator module."""

from .orchestrator import (
    TrainingClient,
    TrainingDecisionClient,
    analyze,
    decision_references,
    route_goal,
    route_is_valid,
    write_report,
)

__all__ = [
    "TrainingClient",
    "TrainingDecisionClient",
    "analyze",
    "decision_references",
    "route_goal",
    "route_is_valid",
    "write_report",
]
