"""Fixtures of the solver tests: optimal control problems with known solutions."""

from collections.abc import Callable
from types import SimpleNamespace
from typing import Annotated

import numpy as np
import numpy.typing as npt
import pytest
from sage.sets.real_set import RealSet

from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, StaticLaw
from skcomplex.components.laws.utils import final, integral
from skcomplex.engine.solvers import BaseSolver
from skcomplex.systems import System

HORIZON = 1.0

type Control = Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]
type Plant = Callable[..., System]


class IntegratorElement(Element):
    """Scalar value driven by its control, which lies between -10 and 10."""

    def __init__(self, label: str, *, x: float = 1.0, u: Annotated[float, RealSet.closed(-10, 10)] = 0.0) -> None:
        super().__init__(label)
        self.x = x
        self.u = u


def _riccati_control(times: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the optimal control of the scalar linear-quadratic problem, `-sinh(1 - t) / cosh(1)`."""
    return -np.sinh(HORIZON - times) / np.cosh(HORIZON)


def _linear_quadratic(solver: BaseSolver | str = 'auto', *, terminal: float = 0.0, cost: bool = True) -> System:
    """Return the prepared problem `x' = u`, `x(0) = 1`, with the cost `∫ (x^2 + u^2) / 2 dt + terminal x(T)^2`."""

    def regulate(s: SimpleNamespace) -> list[DynamicLaw | StaticLaw]:
        """Return the rate of the plant and, with a cost, its objective."""
        plant = s.target
        laws: list[DynamicLaw | StaticLaw] = [DynamicLaw(target=plant.x, rate=plant.u)]
        if cost:
            objective = integral((plant.x**2 + plant.u**2) / 2) + final(terminal * plant.x**2)
            laws.append(StaticLaw(objective=objective, over=[plant.u]))
        return laws

    regulator = Interaction('regulator', roles={'target': 'plant'}, laws=regulate)
    return System(elements=[IntegratorElement('plant')], interactions=[regulator], solver=solver).prepare()


@pytest.fixture
def riccati_control() -> Control:
    """Return the analytic optimal control of the scalar linear-quadratic problem, a function of time."""
    return _riccati_control


@pytest.fixture
def linear_quadratic() -> Plant:
    """Return a function of the solver that gives the prepared scalar linear-quadratic problem."""
    return _linear_quadratic
