"""Coverage-constrained selection and visual token lifetimes."""

from .schedules import SCHEDULES, widths
from .selection import Selection, coverage_frontier, coverage_select, uniform_indices, visual_scores

__all__ = [
    "SCHEDULES",
    "Selection",
    "coverage_frontier",
    "coverage_select",
    "uniform_indices",
    "visual_scores",
    "widths",
]
