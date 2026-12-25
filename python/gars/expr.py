"""Generic expression IR DSL compiled and evaluated natively in Rust."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def _coerce(value: Expr | int | float) -> tuple[Any, ...]:
    if isinstance(value, Expr):
        return value.node
    return ("const", float(value))


class Expr:
    """Expression node compiled into the Rust GA evaluator."""

    __hash__ = None  # type: ignore[assignment]

    def __init__(self, node: tuple[Any, ...]) -> None:
        self.node = node

    def __neg__(self) -> Expr:
        return Expr(("neg", self.node))

    def __abs__(self) -> Expr:
        return Expr(("abs", self.node))

    def __add__(self, other: Expr | int | float) -> Expr:
        return Expr(("add", self.node, _coerce(other)))

    def __radd__(self, other: int | float) -> Expr:
        return Expr(("add", _coerce(other), self.node))

    def __sub__(self, other: Expr | int | float) -> Expr:
        return Expr(("sub", self.node, _coerce(other)))

    def __rsub__(self, other: int | float) -> Expr:
        return Expr(("sub", _coerce(other), self.node))

    def __mul__(self, other: Expr | int | float) -> Expr:
        return Expr(("mul", self.node, _coerce(other)))

    def __rmul__(self, other: int | float) -> Expr:
        return Expr(("mul", _coerce(other), self.node))

    def __truediv__(self, other: Expr | int | float) -> Expr:
        return Expr(("div", self.node, _coerce(other)))

    def __rtruediv__(self, other: int | float) -> Expr:
        return Expr(("div", _coerce(other), self.node))

    def __pow__(self, other: Expr | int | float) -> Expr:
        return Expr(("pow", self.node, _coerce(other)))

    def __rpow__(self, other: int | float) -> Expr:
        return Expr(("pow", _coerce(other), self.node))

    def __lt__(self, other: Expr | int | float) -> Expr:
        return Expr(("lt", self.node, _coerce(other)))

    def __le__(self, other: Expr | int | float) -> Expr:
        return Expr(("le", self.node, _coerce(other)))

    def __gt__(self, other: Expr | int | float) -> Expr:
        return Expr(("gt", self.node, _coerce(other)))

    def __ge__(self, other: Expr | int | float) -> Expr:
        return Expr(("ge", self.node, _coerce(other)))

    def __eq__(self, other: object) -> Expr:  # type: ignore[override]
        if not isinstance(other, Expr | int | float):
            return NotImplemented
        return Expr(("eq", self.node, _coerce(other)))

    def __ne__(self, other: object) -> Expr:  # type: ignore[override]
        if not isinstance(other, Expr | int | float):
            return NotImplemented
        return Expr(("ne", self.node, _coerce(other)))

    def __bool__(self) -> bool:
        raise TypeError(
            "Truth value of an Expr is ambiguous. Use '&', '|', '~' or Where()/when() instead of Python 'and', 'or', 'not', or chained comparisons."
        )

    def __and__(self, other: Expr | int | float) -> Expr:
        return Where(self, Where(other, 1.0, 0.0), 0.0)

    def __or__(self, other: Expr | int | float) -> Expr:
        return Where(self, 1.0, Where(other, 1.0, 0.0))

    def __invert__(self) -> Expr:
        return Where(self, 0.0, 1.0)

    def abs(self) -> Expr:
        return Expr(("abs", self.node))

    def sin(self) -> Expr:
        return Expr(("sin", self.node))

    def cos(self) -> Expr:
        return Expr(("cos", self.node))

    def exp(self) -> Expr:
        return Expr(("exp", self.node))

    def sqrt(self) -> Expr:
        return Expr(("sqrt", self.node))

    def log(self) -> Expr:
        return Expr(("log", self.node))

    def min(self, other: Expr | int | float) -> Expr:
        return Expr(("min", self.node, _coerce(other)))

    def max(self, other: Expr | int | float) -> Expr:
        return Expr(("max", self.node, _coerce(other)))

    def clip(self, low: Expr | int | float, high: Expr | int | float) -> Expr:
        return self.max(low).min(high)

    def pairwise_sum(self) -> Expr:
        return Expr(("pairwise_sum", self.node))

    def eval_batch(
        self,
        population: Any,
        *,
        discrete: bool | None = None,
        parallel_threshold: int = 4096,
    ) -> list[float]:
        """Evaluate this expression natively in Rust across a 2D population batch."""
        from gars._core import eval_expr_batch as _eval_expr_batch

        return _eval_expr_batch(self.node, population, discrete, parallel_threshold)

    def eval_one(
        self,
        individual: Sequence[int | float],
        *,
        discrete: bool | None = None,
    ) -> float:
        """Evaluate this expression natively in Rust on a single individual."""
        from gars._core import eval_expr_batch as _eval_expr_batch

        return _eval_expr_batch(self.node, [individual], discrete, 4096)[0]


class _WhenThen:
    def __init__(self, cond: Expr | int | float, then_expr: Expr | int | float) -> None:
        self._cond = cond
        self._then = then_expr

    def otherwise(self, else_expr: Expr | int | float) -> Expr:
        return Where(self._cond, self._then, else_expr)


class _When:
    def __init__(self, cond: Expr | int | float) -> None:
        self._cond = cond

    def then(self, then_expr: Expr | int | float) -> _WhenThen:
        return _WhenThen(self._cond, then_expr)


def when(cond: Expr | int | float) -> _When:
    """Start a Polars-style `when(cond).then(a).otherwise(b)` expression."""
    return _When(cond)


class _GenesNamespace:
    """Polars-style namespace for individual-level gene expressions."""

    def __getitem__(self, index: int) -> Expr:
        return Gene(index)

    def sum(self) -> Expr:
        return Sum()

    def dot(self, weights: Sequence[float]) -> Expr:
        return Dot(weights)

    def dot_nz(self, weights: Sequence[float]) -> Expr:
        return DotNz(weights)

    def sum_lookup(self, table: Sequence[float]) -> Expr:
        return SumLookup(table)

    def tour_lookup(self, matrix: Sequence[Sequence[float]]) -> Expr:
        return TourLookup(matrix)

    def count_distinct(self, lookup: Sequence[int] | None = None) -> Expr:
        return CountDistinct(lookup)

    def group_count_max(self, lookup: Sequence[int] | None = None) -> Expr:
        return GroupCountMax(lookup)

    def group_sum_max(
        self,
        slot_groups: Sequence[int],
        weights: Sequence[float] | None = None,
    ) -> Expr:
        return GroupSumMax(slot_groups, weights)

    def bin_load_max(self, weights: Sequence[float]) -> Expr:
        return BinLoadMax(weights)

    def quad_form(self, matrix: Sequence[Sequence[float]]) -> Expr:
        return QuadForm(matrix)


class _PairNamespace:
    """Polars-style namespace for pairwise `(i, j)` gene expressions."""

    i = Expr(("idx_i",))
    j = Expr(("idx_j",))
    gi = Expr(("gene_i",))
    gj = Expr(("gene_j",))

    def lookup_pos(self, matrix: Sequence[Sequence[float]]) -> Expr:
        return Expr(("lookup_pos", [[float(x) for x in row] for row in matrix]))

    def lookup_genes(self, matrix: Sequence[Sequence[float]]) -> Expr:
        return Expr(("lookup_genes", [[float(x) for x in row] for row in matrix]))


genes = _GenesNamespace()
pair = _PairNamespace()


def Const(value: float) -> Expr:
    return Expr(("const", float(value)))


lit = Const


def Gene(index: int) -> Expr:
    return Expr(("gene", int(index)))


def Sum() -> Expr:
    return Expr(("sum",))


def Dot(weights: Sequence[float]) -> Expr:
    return Expr(("dot", [float(w) for w in weights]))


def DotNz(weights: Sequence[float]) -> Expr:
    return Expr(("dot_nz", [float(w) for w in weights]))


def SumLookup(table: Sequence[float]) -> Expr:
    return Expr(("sum_lookup", [float(v) for v in table]))


def TourLookup(matrix: Sequence[Sequence[float]]) -> Expr:
    return Expr(("tour_lookup", [[float(x) for x in row] for row in matrix]))


def CountDistinct(lookup: Sequence[int] | None = None) -> Expr:
    if lookup is None:
        return Expr(("count_distinct",))
    return Expr(("count_distinct_lookup", [int(v) for v in lookup]))


def GroupCountMax(lookup: Sequence[int] | None = None) -> Expr:
    if lookup is None:
        return Expr(("group_count_max",))
    return Expr(("group_count_max_lookup", [int(v) for v in lookup]))


def GroupSumMax(
    slot_groups: Sequence[int],
    weights: Sequence[float] | None = None,
) -> Expr:
    w = [float(v) for v in weights] if weights is not None else None
    return Expr(("group_sum_max", [int(g) for g in slot_groups], w))


def BinLoadMax(weights: Sequence[float]) -> Expr:
    return Expr(("bin_load_max", [float(w) for w in weights]))


def QuadForm(matrix: Sequence[Sequence[float]]) -> Expr:
    return Expr(("quad_form", [[float(x) for x in row] for row in matrix]))


def Abs(value: Expr | int | float) -> Expr:
    return Expr(("abs", _coerce(value)))


def Sin(value: Expr | int | float) -> Expr:
    return Expr(("sin", _coerce(value)))


def Cos(value: Expr | int | float) -> Expr:
    return Expr(("cos", _coerce(value)))


def Exp(value: Expr | int | float) -> Expr:
    return Expr(("exp", _coerce(value)))


def Sqrt(value: Expr | int | float) -> Expr:
    return Expr(("sqrt", _coerce(value)))


def Log(value: Expr | int | float) -> Expr:
    return Expr(("log", _coerce(value)))


def Min(a: Expr | int | float, b: Expr | int | float) -> Expr:
    return Expr(("min", _coerce(a), _coerce(b)))


def Max(a: Expr | int | float, b: Expr | int | float) -> Expr:
    return Expr(("max", _coerce(a), _coerce(b)))


def Where(
    cond: Expr | int | float,
    then_expr: Expr | int | float,
    else_expr: Expr | int | float,
) -> Expr:
    return Expr(("where", _coerce(cond), _coerce(then_expr), _coerce(else_expr)))


def PairwiseSum(pair_expr: Expr) -> Expr:
    return Expr(("pairwise_sum", pair_expr.node))


def eval_expr_batch(
    exprs: Sequence[Expr | int | float],
    population: Any,
    *,
    discrete: bool | None = None,
    parallel_threshold: int = 4096,
) -> list[list[float]]:
    """Evaluate multiple expressions natively in Rust in a single CSE-shared batch pass."""
    from gars._core import eval_multi_expr_batch as _eval_multi_expr_batch

    return _eval_multi_expr_batch(
        [_coerce(e) for e in exprs], population, discrete, parallel_threshold
    )


IdxI = pair.i
IdxJ = pair.j
GeneI = pair.gi
GeneJ = pair.gj
