"""Optional SciPy and Optuna integrations for ``gars``."""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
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

_INTEGRATION_MODULES = {
    "GarsSampler": "gars.integrations.optuna",
    "GarsOptimizeResult": "gars.integrations.scipy",
    "gars_minimize": "gars.integrations.scipy",
    "scipy_minimize_method": "gars.integrations.scipy",
}


def __getattr__(name: str) -> Any:
    mod_name = _INTEGRATION_MODULES.get(name)
    if mod_name is not None:
        mod = importlib.import_module(mod_name)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
