"""The yield, extraction, and investment of capital that extracts a natural resource, nonrenewable or renewable."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Sequence
from types import SimpleNamespace

from sage.all__sagemath_symbolics import Expression

from skcomplex.core.components.laws.utils import clip, series

RESOURCE_LEVELS = (0.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0)
YIELD_LEVELS = (0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)


def get_efficiency(holder: SimpleNamespace, yields: Sequence[float]) -> Expression:
    """Return the yield per unit of capital, a table of the resource stock."""
    return series(holder.resource, RESOURCE_LEVELS, yields)


def get_investment(holder: SimpleNamespace, revenue: Expression, rates: SimpleNamespace) -> Expression:
    """Return the investment.

    It is the profit of a revenue clipped to the growth goal per unit of capital, at the cost and the growth goal of
    `rates`.
    """
    return clip(revenue - rates.cost * holder.capital, 0, rates.growth_goal * holder.capital)


def harvest(holder: SimpleNamespace, yields: Sequence[float]) -> Expression:
    """Return the harvest or extraction.

    It is the capital times the yield per unit of capital.
    """
    return holder.capital * get_efficiency(holder, yields)


__all__: list[str] = [
    'RESOURCE_LEVELS',
    'YIELD_LEVELS',
    'get_efficiency',
    'get_investment',
    'harvest',
]
