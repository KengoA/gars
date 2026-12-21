"""fast-ga: Generic genetic algorithm solver with a PyO3/Rayon Rust backend."""

from fast_ga._core import make_sum_scorer_capsule
from fast_ga.solver import GA, GAConfig, GAResult, uniform_slots

__version__ = "0.1.0"

__all__ = [
    "GA",
    "GAConfig",
    "GAResult",
    "__version__",
    "make_sum_scorer_capsule",
    "uniform_slots",
]
