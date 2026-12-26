"""Zero-dependency ecosystem runtime adapters for SciPy and Optuna."""

from gars.integrations.optuna import GarsSampler
from gars.integrations.scipy import (
    GarsOptimizeResult,
    gars_minimize,
    scipy_minimize_method,
)

__all__ = [
    "GarsOptimizeResult",
    "GarsSampler",
    "gars_minimize",
    "scipy_minimize_method",
]
