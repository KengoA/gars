"""gars: Generic genetic algorithm solver with a PyO3/Rayon Rust backend."""

import importlib
from typing import Any

from gars._core import (
    ContinuousAskTell,
    ContinuousMultiAskTell,
    ContinuousSession,
    DiscreteAskTell,
    DiscreteMultiAskTell,
    GASession,
    MixedAskTell,
    MixedMultiAskTell,
    MixedSession,
    compute_hypervolume,
)
from gars.expr import (
    Abs,
    BinLoadMax,
    Const,
    Cos,
    CountDistinct,
    Dot,
    DotNz,
    Exp,
    Expr,
    Gene,
    GeneI,
    GeneJ,
    GroupCountMax,
    GroupSumMax,
    IdxI,
    IdxJ,
    Log,
    Max,
    Min,
    PairwiseSum,
    QuadForm,
    Sin,
    Sqrt,
    Sum,
    SumLookup,
    TourLookup,
    Where,
    eval_expr_batch,
    genes,
    lit,
    pair,
    when,
)
from gars.solver import (
    GA,
    ContinuousConfig,
    ContinuousGA,
    ContinuousResult,
    DiscreteConfig,
    DiscreteGA,
    DiscreteResult,
    GAConfig,
    GAResult,
    MixedConfig,
    MixedGA,
    MixedResult,
    ParetoResult,
    crowding_distance,
    non_dominated_sort,
    uniform_bounds,
    uniform_slots,
)

__version__ = "0.12.1"

__all__ = [
    "ContinuousAskTell",
    "ContinuousConfig",
    "ContinuousGA",
    "ContinuousMultiAskTell",
    "ContinuousResult",
    "ContinuousSession",
    "DiscreteAskTell",
    "DiscreteConfig",
    "DiscreteGA",
    "DiscreteMultiAskTell",
    "DiscreteResult",
    "GA",
    "GAConfig",
    "GAResult",
    "GASession",
    "MixedAskTell",
    "MixedConfig",
    "MixedGA",
    "MixedMultiAskTell",
    "MixedResult",
    "MixedSession",
    "ParetoResult",
    "__version__",
    "compute_hypervolume",
    "crowding_distance",
    "eval_expr_batch",
    "non_dominated_sort",
    "uniform_bounds",
    "uniform_slots",
    "Expr",
    "Abs",
    "BinLoadMax",
    "Const",
    "Cos",
    "CountDistinct",
    "Dot",
    "DotNz",
    "Exp",
    "Gene",
    "GeneI",
    "GeneJ",
    "GroupCountMax",
    "GroupSumMax",
    "IdxI",
    "IdxJ",
    "Log",
    "Max",
    "Min",
    "PairwiseSum",
    "QuadForm",
    "Sin",
    "Sqrt",
    "Sum",
    "SumLookup",
    "TourLookup",
    "Where",
    "genes",
    "lit",
    "pair",
    "when",
]

_LAZY_INTEGRATIONS = frozenset(
    {
        "GarsOptimizeResult",
        "GarsSampler",
        "gars_minimize",
        "scipy_minimize_method",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_INTEGRATIONS:
        integrations = importlib.import_module("gars.integrations")
        val = getattr(integrations, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
