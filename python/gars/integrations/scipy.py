"""SciPy ``scipy.optimize.minimize`` custom method adapter backed by ``gars``."""

import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from gars.solver import ContinuousConfig, ContinuousGA


class GarsOptimizeResult(dict[str, Any]):
    """Attribute-accessible optimization result compatible with ``scipy.optimize.OptimizeResult``."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def __delattr__(self, name: str) -> None:
        try:
            del self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def _as_1d_floats(val: Any) -> list[float]:
    if isinstance(val, Iterable) and not isinstance(val, str | bytes):
        return [float(v) for v in val]
    return [float(val)]


def _normalize_bounds(
    x0: Sequence[float] | None,
    bounds: Any,
    default_half_width: float,
) -> tuple[list[tuple[float, float]], list[float] | None]:
    if not math.isfinite(default_half_width) or default_half_width <= 0.0:
        raise ValueError("default_half_width must be > 0 and finite")
    x0_list = [float(v) for v in x0] if x0 is not None else None
    if bounds is None:
        if not x0_list:
            raise ValueError("Provide non-empty x0 or bounds")
        box = []
        for x in x0_list:
            w = default_half_width * max(1.0, abs(x))
            box.append((x - w, x + w))
        return box, x0_list

    if hasattr(bounds, "lb") and hasattr(bounds, "ub"):
        raw_pairs = list(zip(bounds.lb, bounds.ub))
    else:
        raw_pairs = [(b[0], b[1]) for b in bounds]

    if not raw_pairs:
        raise ValueError("bounds cannot be empty")
    if x0_list is not None and len(x0_list) != len(raw_pairs):
        raise ValueError(
            f"x0 length ({len(x0_list)}) must match bounds length ({len(raw_pairs)})"
        )

    norm_bounds: list[tuple[float, float]] = []
    for j, (lo_raw, hi_raw) in enumerate(raw_pairs):
        center = x0_list[j] if x0_list is not None else 0.0
        span = default_half_width * max(1.0, abs(center))
        lo_f = float("-inf") if lo_raw is None else float(lo_raw)
        hi_f = float("inf") if hi_raw is None else float(hi_raw)
        lo_fin = math.isfinite(lo_f)
        hi_fin = math.isfinite(hi_f)
        if not lo_fin and not hi_fin:
            lo_f, hi_f = center - span, center + span
        elif not lo_fin:
            lo_f = hi_f - 2.0 * span
        elif not hi_fin:
            hi_f = lo_f + 2.0 * span
        if lo_f >= hi_f:
            raise ValueError(f"invalid bounds at index {j}: ({lo_f}, {hi_f})")
        norm_bounds.append((lo_f, hi_f))

    clamped_x0 = (
        [min(hi, max(lo, x)) for x, (lo, hi) in zip(x0_list, norm_bounds)]
        if x0_list is not None
        else None
    )
    return norm_bounds, clamped_x0


def _eval_linear_matrix(mat: Any, x: list[float]) -> list[float]:
    rows = list(mat.tolist() if hasattr(mat, "tolist") else mat)
    if not rows:
        return []
    if isinstance(rows[0], Iterable) and not isinstance(rows[0], str | bytes):
        return [sum(float(a) * xj for a, xj in zip(row, x)) for row in rows]
    return [sum(float(a) * xj for a, xj in zip(rows, x))]


def _make_dict_constraint_eval(
    ctype: str,
    cfun: Callable[..., Any],
    cargs: tuple[Any, ...],
    eq_tol: float,
) -> Callable[[list[float]], list[float]]:
    if ctype == "ineq":

        def _eval_ineq(x: list[float]) -> list[float]:
            return [-v for v in _as_1d_floats(cfun(x, *cargs))]

        return _eval_ineq

    def _eval_eq(x: list[float]) -> list[float]:
        return [abs(v) - eq_tol for v in _as_1d_floats(cfun(x, *cargs))]

    return _eval_eq


def _make_bound_constraint_eval(
    is_fun: bool,
    fn_or_mat: Any,
    lb_vec: list[float],
    ub_vec: list[float],
    eq_tol: float,
) -> Callable[[list[float]], list[float]]:
    def _eval_bound(x: list[float]) -> list[float]:
        vals = (
            _as_1d_floats(fn_or_mat(x)) if is_fun else _eval_linear_matrix(fn_or_mat, x)
        )
        m = len(vals)
        lb_b = lb_vec * m if len(lb_vec) == 1 and m > 1 else lb_vec
        ub_b = ub_vec * m if len(ub_vec) == 1 and m > 1 else ub_vec
        out: list[float] = []
        for v, lo, hi in zip(vals, lb_b, ub_b):
            if math.isfinite(lo) and lo == hi:
                out.append(abs(v - lo) - eq_tol)
            else:
                if math.isfinite(lo):
                    out.append(lo - v)
                if math.isfinite(hi):
                    out.append(v - hi)
        return out

    return _eval_bound


def _compile_scipy_constraints(
    constraints: Any,
    eq_tol: float,
) -> Callable[[list[float]], list[float]] | None:
    if constraints is None:
        return None
    items: list[Any]
    if isinstance(constraints, dict) or not isinstance(constraints, Sequence):
        items = [constraints]
    else:
        items = list(constraints)
    if not items:
        return None

    evaluators: list[Callable[[list[float]], list[float]]] = []
    for c in items:
        if isinstance(c, dict):
            ctype = c.get("type", "ineq")
            if ctype not in ("ineq", "eq"):
                raise ValueError(f"Unsupported SciPy constraint type: {ctype!r}")
            cfun = c["fun"]
            cargs = tuple(c.get("args", ()))
            evaluators.append(_make_dict_constraint_eval(ctype, cfun, cargs, eq_tol))
        elif (
            hasattr(c, "lb")
            and hasattr(c, "ub")
            and (hasattr(c, "fun") or hasattr(c, "A"))
        ):
            lbs = _as_1d_floats(c.lb)
            ubs = _as_1d_floats(c.ub)
            has_fun = hasattr(c, "fun")
            cfun_obj = c.fun if has_fun else c.A
            evaluators.append(
                _make_bound_constraint_eval(has_fun, cfun_obj, lbs, ubs, eq_tol)
            )
        else:
            raise TypeError(f"Unsupported SciPy constraint specification: {c!r}")

    def combined(x: list[float]) -> list[float]:
        g: list[float] = []
        for ev in evaluators:
            g.extend(ev(x))
        return g if g else [0.0]

    return combined


def scipy_minimize_method(
    *,
    algorithm: str = "cmaes",
    n_pop: int = 64,
    n_gen: int = 80,
    n_breed: int | None = None,
    n_mutate: int | None = None,
    n_compound: int = 2,
    crossover: str = "sbx",
    mutation: str = "gaussian",
    mutation_sigma: float = 0.2,
    pso_topology: str = "gbest",
    selection: str = "tournament",
    tournament_k: int = 3,
    seed: int | None = None,
    parallel_threshold: int = 4096,
    patience: int | None = None,
    tol: float = 1e-9,
    eq_tol: float = 1e-6,
    max_time: float | None = None,
    max_evals: int | None = None,
    eliminate_duplicates: bool = False,
    batch: bool = False,
    default_half_width: float = 10.0,
) -> Callable[..., GarsOptimizeResult]:
    """Build a callable ``method`` pluggable directly into ``scipy.optimize.minimize``.

    Example::

        from scipy.optimize import minimize
        from gars.integrations import scipy_minimize_method

        res = minimize(
            fun,
            x0=[1.5, -2.0],
            method=scipy_minimize_method(algorithm="cmaes", n_pop=48, seed=42),
            bounds=[(-5.0, 5.0), (-5.0, 5.0)],
        )
    """

    def _method(
        fun: Callable[..., Any],
        x0: Sequence[float] | None = None,
        args: tuple[Any, ...] = (),
        **kwargs: Any,
    ) -> GarsOptimizeResult:
        bounds_arg = kwargs.get("bounds")
        constraints_arg = kwargs.get("constraints")
        callback = kwargs.get("callback")

        eff_algo = str(kwargs.get("algorithm", algorithm))
        eff_pop = int(kwargs.get("n_pop", kwargs.get("popsize", n_pop)))
        eff_gen = int(kwargs.get("n_gen", kwargs.get("maxiter", n_gen)))
        eff_breed = (
            int(kwargs["n_breed"])
            if "n_breed" in kwargs
            else (n_breed if n_breed is not None else max(2, eff_pop // 2))
        )
        eff_mutate = (
            int(kwargs["n_mutate"])
            if "n_mutate" in kwargs
            else (n_mutate if n_mutate is not None else max(2, eff_pop // 2))
        )
        eff_compound = int(kwargs.get("n_compound", n_compound))
        eff_seed = kwargs.get("seed", seed)
        eff_tol = float(
            kwargs["ftol"]
            if "ftol" in kwargs and kwargs["ftol"] is not None
            else (
                kwargs["tol"] if "tol" in kwargs and kwargs["tol"] is not None else tol
            )
        )
        eff_eq_tol = float(kwargs.get("eq_tol", eq_tol))
        eff_max_evals = kwargs.get("max_evals", kwargs.get("maxfev", max_evals))
        eff_batch = bool(kwargs.get("batch", batch))

        norm_bounds, clamped_x0 = _normalize_bounds(x0, bounds_arg, default_half_width)
        c_fn = _compile_scipy_constraints(constraints_arg, eff_eq_tol)

        extra_init = kwargs.get("initial_population")
        seeds: list[list[float]] = []
        if clamped_x0 is not None:
            seeds.append(clamped_x0)
        if extra_init is not None:
            seeds.extend([float(v) for v in row] for row in extra_init)

        cfg = ContinuousConfig(
            n_pop=eff_pop,
            n_gen=eff_gen,
            n_breed=eff_breed,
            n_mutate=eff_mutate,
            n_compound=eff_compound,
            crossover=crossover,
            mutation=mutation,
            mutation_sigma=mutation_sigma,
            algorithm=eff_algo,
            pso_topology=pso_topology,
            selection=selection,
            tournament_k=tournament_k,
            seed=eff_seed,
            parallel_threshold=parallel_threshold,
            patience=patience,
            tol=eff_tol,
            minimize=True,
            eq_tol=eff_eq_tol,
            max_time=max_time,
            max_evals=int(eff_max_evals) if eff_max_evals is not None else None,
            eliminate_duplicates=eliminate_duplicates,
        )
        solver = ContinuousGA(norm_bounds, cfg)

        nfev = 0
        best_seen_x: list[float] = (
            list(clamped_x0)
            if clamped_x0 is not None
            else [(lo + hi) * 0.5 for lo, hi in norm_bounds]
        )
        best_seen_fun = float("inf")

        def eval_batch(pop: list[list[float]]) -> Any:
            nonlocal nfev, best_seen_x, best_seen_fun
            if eff_batch:
                raw_scores = fun(pop, *args)
                scores_list = _as_1d_floats(raw_scores)
                nfev += len(scores_list)
                for ind, sc in zip(pop, scores_list):
                    if sc < best_seen_fun:
                        best_seen_fun = sc
                        best_seen_x = list(ind)
                return scores_list
            scores_out: list[float] = []
            for ind in pop:
                sc = float(fun(ind, *args))
                scores_out.append(sc)
                if sc < best_seen_fun:
                    best_seen_fun = sc
                    best_seen_x = list(ind)
            nfev += len(scores_out)
            return scores_out

        stopped_by_cb = False

        def on_gen(_gen: int, cur_best: float) -> bool:
            nonlocal stopped_by_cb
            assert callback is not None
            inter = GarsOptimizeResult(x=list(best_seen_x), fun=float(cur_best))
            try:
                try:
                    cb_ret = callback(inter)
                except TypeError:
                    cb_ret = callback(list(best_seen_x))
            except StopIteration:
                stopped_by_cb = True
                return False
            if cb_ret is True:
                stopped_by_cb = True
                return False
            return True

        res = solver.fit(
            fitness_batch=eval_batch,
            constraints=c_fn,
            initial_population=seeds if seeds else None,
            on_generation=on_gen if callback is not None else None,
        )

        best_x = list(res.best_individual)
        best_fun = float(res.best_score)
        maxcv = 0.0
        if c_fn is not None:
            g_vals = c_fn(best_x)
            maxcv = max(0.0, *(float(v) for v in g_vals))
        feasible = bool(res.is_feasible)
        if stopped_by_cb:
            status = 1
            msg = "Optimization terminated early by callback."
        elif feasible:
            status = 0
            msg = "Optimization terminated successfully."
        else:
            status = 2
            msg = "Optimization finished without finding a feasible solution."

        return GarsOptimizeResult(
            x=best_x,
            fun=best_fun,
            success=feasible,
            status=status,
            message=msg,
            nfev=nfev,
            nit=len(res.history),
            maxcv=maxcv,
            population=res.population,
            history=res.history,
        )

    return _method


def gars_minimize(
    fun: Callable[..., Any],
    x0: Sequence[float] | None = None,
    *,
    args: tuple[Any, ...] = (),
    bounds: Any = None,
    constraints: Any = None,
    callback: Callable[..., Any] | None = None,
    algorithm: str = "cmaes",
    n_pop: int = 64,
    n_gen: int = 80,
    n_compound: int = 2,
    seed: int | None = None,
    batch: bool = False,
    **options: Any,
) -> GarsOptimizeResult:
    """Minimize ``fun`` directly with ``gars`` using a SciPy-compatible signature."""
    method = scipy_minimize_method(
        algorithm=algorithm,
        n_pop=n_pop,
        n_gen=n_gen,
        n_compound=n_compound,
        seed=seed,
        batch=batch,
    )
    return method(
        fun,
        x0,
        args=args,
        bounds=bounds,
        constraints=constraints,
        callback=callback,
        **options,
    )
