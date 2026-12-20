"""VirtualBiopsy: geometry-only multi-core spatial sampling optimization."""

from .engine import (
    ARMS,
    SUPPORTED,
    frozen_plan,
    operation_plan,
    plan_sampling,
    read_mask,
    summarize,
    validated,
)
from .assessment import loss49, oracle49

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "ARMS",
    "SUPPORTED",
    "read_mask",
    "validated",
    "plan_sampling",
    "frozen_plan",
    "operation_plan",
    "summarize",
    "loss49",
    "oracle49",
]
