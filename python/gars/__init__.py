"""gars: Generic genetic algorithm solver with a PyO3/Rayon Rust backend."""

from gars._core import GASession
from gars.expr import (
    Abs,
    Const,
    Dot,
    DotNz,
    Expr,
    Gene,
    GeneI,
    GeneJ,
    IdxI,
    IdxJ,
    Max,
    Min,
    PairwiseSum,
    Sum,
    SumLookup,
    Where,
    genes,
    lit,
    pair,
    when,
)
from gars.solver import GA, GAConfig, GAResult, uniform_slots

__version__ = "0.4.0"

__all__ = [
    "GA",
    "GAConfig",
    "GAResult",
    "GASession",
    "__version__",
    "uniform_slots",
    "Expr",
    "Abs",
    "Const",
    "Dot",
    "DotNz",
    "Gene",
    "GeneI",
    "GeneJ",
    "IdxI",
    "IdxJ",
    "Max",
    "Min",
    "PairwiseSum",
    "Sum",
    "SumLookup",
    "Where",
    "genes",
    "lit",
    "pair",
    "when",
]
