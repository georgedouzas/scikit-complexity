"""Coupled maps of the temperatures of the soil surface and of the deeper soil."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from collections.abc import Mapping, Sequence

import numpy as np

from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.types import Observable
from ...general.dynamics import DynamicalSystem
from ...general.dynamics.types import Equations


class SoilTemperatureSystem(DynamicalSystem):
    """The coupled maps of the surface and deeper temperatures of the soil.

    The dimensionless surface temperature `x` follows the energy balance of the ground, reduced to a logistic map, and
    the deeper soil temperature `y` relaxes towards it: `x_{n+1} = r x_n (1 - x_n) + epsilon y_n` and `y_{n+1} = epsilon
    (x_n + y_n)`. Apart from the origin, the fixed point is `x* = (r + epsilon^2 / (1 - epsilon) - 1) / r` and `y* =
    epsilon x* / (1 - epsilon)`. The system has the temperatures `soil.x` and `soil.y`.

    `simulate()` runs to time 200 in frames 1 apart by default.

    Args:
        x:
            The initial dimensionless surface temperature.

        y:
            The initial dimensionless deeper soil temperature.

        r:
            The logistic parameter of the surface energy balance.

        epsilon:
            The coupling between the surface and the deeper soil.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem and recorded at every frame.

        invariants:
            The tolerance of each observable that must stay constant, or `None` for none.

        bindings:
            The system variable and the role of data variables, by the name of the data variable, or `None` to bind
            every data variable to the system variable of its name.

        learning:
            What `prepare` learns from the history of its data, `None` for nothing, `'run'`, or `'nudging'`.

        learning_params:
            The settings of the learning option, or `None` for its defaults.

        solver:
            The solver of the problem: `'auto'` for the one the system chooses, the name of a solver, such as
            `'runge_kutta'`, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Mimić, Mihailović, and Budinčević 2013
        - Mihailović et al. 2023

    Examples:
        >>> from skcomplex.systems.physics.climate import SoilTemperatureSystem
        >>> SoilTemperatureSystem(r=2.5).prepare().system_.get_params()['equations__r']
        2.5
    """

    _horizon = np.arange(201.0)

    _topics = ('discrete map', 'coupled maps', 'chaos', 'land surface')

    def __init__(
        self,
        *,
        x: float = 0.3,
        y: float = 0.1,
        r: float = 3.8,
        epsilon: float = 0.1,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = 'auto',
        solver_params: Mapping[str, object] | None = None,
        backend: BaseBackend | str = 'auto',
        backend_params: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(
            element='soil',
            time='discrete',
            label=label,
            random_state=random_state,
            observables=observables,
            invariants=invariants,
            bindings=bindings,
            learning=learning,
            learning_params=learning_params,
            solver=solver,
            solver_params=solver_params,
            backend=backend,
            backend_params=backend_params,
        )
        self.x = x
        self.y = y
        self.r = r
        self.epsilon = epsilon

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state."""
        return {
            'x': self.x,
            'y': self.y,
        }

    def _get_parameters(self) -> dict[str, object]:
        """Return the parameters of the equations."""
        return {
            'r': self.r,
            'epsilon': self.epsilon,
        }

    def _get_equations(self) -> Equations:
        """Return the coupled maps of the surface and deeper temperatures of the soil."""
        return {
            'x': lambda s: s.r * s.target.x * (1 - s.target.x) + s.epsilon * s.target.y,
            'y': lambda s: s.epsilon * (s.target.x + s.target.y),
        }
