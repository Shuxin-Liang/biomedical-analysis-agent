"""Shared, append-only run state and JSON contract helpers."""

from .state import RunState, digest, enum, object_schema, write_json

SharedAnalysisState = RunState

__all__ = ["SharedAnalysisState", "digest", "enum", "object_schema", "write_json"]
