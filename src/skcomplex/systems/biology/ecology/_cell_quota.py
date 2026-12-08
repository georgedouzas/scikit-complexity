"""Ecology systems: phytoplankton growth limited by its internal nutrient quota."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
from sage.all__sagemath_symbolics import Expression

from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.types import Observable
from ...general.dynamics import DynamicalSystem
from ...general.dynamics.types import Equations


class DroopCellQuotaSystem(DynamicalSystem):
    """The Droop system of a phytoplankton that grows on its stored nutrient.

    The growth rate of the phytoplankton follows the nutrient stored in its cells.

    The growth rate `r_inf (1 - q / Q)` rises with the quota `Q` and saturates at `r_inf`. Under a constant external
    nutrient the quota settles at `Q* = q + v / r_inf`, where `v = vmax R / (g + R)` is the uptake, and the biomass then
    grows exponentially at `r_inf (1 - q / Q*) - d`. The book gives no values for this system, so the defaults are in
    units of the minimum quota, the maximum growth rate, and the half saturation, with time in days. The system has the
    quota `algae.Q` and the biomass `algae.P`.

    `simulate()` runs to time 20 in frames 0.1 apart by default.

    Args:
        Q:
            The initial cell quota.

        P:
            The initial biomass.

        r_inf:
            The growth rate for an infinite quota.

        q:
            The minimum quota, at which growth stops.

        vmax:
            The maximum uptake rate.

        g:
            The external nutrient at which the uptake is half its maximum.

        R:
            The external nutrient concentration.

        d:
            The death rate.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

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
        - Padmanabhan, Meskin, and Al Moustafa 2021
        - Droop 1973

    Examples:
        >>> from skcomplex.systems.biology.ecology import DroopCellQuotaSystem
        >>> DroopCellQuotaSystem(R=4.0).prepare().system_.get_params()['equations__R']
        4.0
    """

    _horizon = np.arange(201) * 0.1

    _topics = ('population growth', 'ode', 'nutrient', 'cell quota', 'phytoplankton')

    def __init__(
        self,
        *,
        Q: float = 1.5,
        P: float = 1.0,
        r_inf: float = 1.0,
        q: float = 1.0,
        vmax: float = 2.0,
        g: float = 1.0,
        R: float = 1.0,
        d: float = 0.1,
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
            element='algae',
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
        self.Q = Q
        self.P = P
        self.r_inf = r_inf
        self.q = q
        self.vmax = vmax
        self.g = g
        self.R = R
        self.d = d

    def _get_states(self) -> dict[str, object]:
        """Return the initial value of every state by name."""
        return {
            'Q': self.Q,
            'P': self.P,
        }

    def _get_parameters(self) -> dict[str, object]:
        """Return the value of every parameter by name."""
        return {
            'r_inf': self.r_inf,
            'q': self.q,
            'vmax': self.vmax,
            'g': self.g,
            'R': self.R,
            'd': self.d,
        }

    def _get_equations(self) -> Equations:
        """Return the uptake and dilution of the quota and the growth and death of biomass."""
        return {
            'Q': lambda s: s.vmax * s.R / (s.g + s.R) - self._get_growth(s) * s.target.Q,
            'P': lambda s: (self._get_growth(s) - s.d) * s.target.P,
        }

    def _get_growth(self, s: SimpleNamespace) -> Expression:
        """Return `growth` from the namespace of an equation."""
        return s.r_inf * (1 - s.q / s.target.Q)
