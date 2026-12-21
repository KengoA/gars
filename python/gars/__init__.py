"""gars: Generic genetic algorithm solver with a PyO3/Rayon Rust backend."""

from gars._core import (
    make_knapsack_scorer_capsule,
    make_nqueens_scorer_capsule,
    make_sum_scorer_capsule,
)
from gars.solver import GA, GAConfig, GAResult, uniform_slots

__version__ = "0.1.0"

__all__ = [
    "GA",
    "GAConfig",
    "GAResult",
    "__version__",
    "make_knapsack_scorer_capsule",
    "make_nqueens_scorer_capsule",
    "make_sum_scorer_capsule",
    "uniform_slots",
]
