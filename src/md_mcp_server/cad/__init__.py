"""CAD geometry validation, seamline solving, and declarative garment DSL compiler."""

from .garment_dsl import (
    CompiledGarmentBatch,
    GarmentDSLCompileError,
    apply_straight_edge_splits,
    compile_garment_batch,
)
from .geometry_validator import (
    GeometryValidationError,
    LogicalBoundarySegment,
    PatternVertex,
    ValidatedPatternGeometry,
    parse_raw_vertices,
    validate_and_normalize_pattern,
)
from .seam_solver import (
    ResolvedSeamSpec,
    SeamValidationError,
    resolve_seam_between_validated_patterns,
)

__all__ = [
    "CompiledGarmentBatch",
    "GarmentDSLCompileError",
    "GeometryValidationError",
    "LogicalBoundarySegment",
    "PatternVertex",
    "ResolvedSeamSpec",
    "SeamValidationError",
    "ValidatedPatternGeometry",
    "apply_straight_edge_splits",
    "compile_garment_batch",
    "parse_raw_vertices",
    "resolve_seam_between_validated_patterns",
    "validate_and_normalize_pattern",
]
