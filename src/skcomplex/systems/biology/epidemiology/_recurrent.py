"""Epidemiology systems: recurrent outbreaks in discrete time.

The immunity lasts a fixed period.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import Expression, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.laws.utils import where
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable

MAX_RECOVERY = 12


class EpidemicCenterElement(Element):
    """City in a discrete-time SIRS epidemic.

    An infection lasts one step and immunity `recovery` steps, a parameter of the visits that update the city.

    The state keeps the infected fractions of the last 12 steps, so the recovery time is at most 12.

    Args:
        label:
            The label of the center.

        x:
            The initial fraction of infected individuals.

        values:
            Further values by name, such as the past fractions `'x[-1]'` that the immunity reads, or `None`.

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import EpidemicCenterElement
        >>> EpidemicCenterElement('city', x=0.01).x
        0.01
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        values: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(label, values=values)
        self.x = x


class DelayedSIRSSystem(BaseSystem):
    """Two cities with recurrent outbreaks of a disease.

    The disease has fixed infection and immunity periods.

    With one infected step and `recovery` immune steps, each city follows `x' = a x (1 - x - x(t-1) - ... -
    x(t-recovery))`, which reduces to the logistic map without immunity. Outbreaks recur like relaxation oscillations,
    and the visits of a fraction `e` of the infected couple the two cities, whose outbreaks lock in or out of phase. The
    system has the centers `first` and `second`.

    `simulate()` runs to time 200 in frames 1 apart by default.

    Args:
        first:
            The initial infected fraction of the first city.

        second:
            The initial infected fraction of the second city.

        a:
            The rate of transmission per contact.

        recovery:
            The number of steps a recovered individual stays immune, at most 12.

        e:
            The fraction of the infected who visit the other city.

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
        - Gros 2015
        - He and Stone 2003

    Examples:
        >>> from skcomplex.systems.biology.epidemiology import DelayedSIRSSystem
        >>> DelayedSIRSSystem().prepare().system_.elements[0].x
        0.01
    """

    _horizon = np.arange(201.0)

    _topics = ('compartments', 'discrete map', 'delay', 'synchronization', 'relaxation oscillation')

    def __init__(
        self,
        *,
        first: float = 0.01,
        second: float = 0.0,
        a: Annotated[float, RealSet.closed_open(0, oo)] = 2.0,
        recovery: Annotated[int, RealSet.closed(0, MAX_RECOVERY)] = 6,
        e: Annotated[float, RealSet.closed(0, 1)] = 0.005,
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
            label,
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
        self.first = first
        self.second = second
        self.a = a
        self.recovery = recovery
        self.e = e

    @staticmethod
    def _get_infected_or_immune(s: SimpleNamespace) -> Expression:
        """Return the fraction of the target center that cannot be infected.

        The fraction is the one infected now or in the last `recovery` steps.
        """
        center = s.target
        past = sum(where(step <= s.recovery, center.x(t=s.t - step), 0) for step in range(1, MAX_RECOVERY + 1))
        return center.x + past

    def _get_next_infected(self, s: SimpleNamespace) -> list[BaseLaw]:
        """Return the update `a (x + e y) s` of the infected fraction of a center.

        The center is visited by the infected of another one.

        The center is the target, `y` and `e` are the infected fraction of the other center and the fraction of them who
        visit, and `s = 1 - x - x(t - 1) - ... - x(t - recovery)` is the susceptible fraction of the center.
        """
        home, away = s.target, s.other
        infected = s.a * (home.x + s.e * away.x) * (1 - self._get_infected_or_immune(s))
        return [UpdateLaw(home.x, infected)]

    def _build_system(self) -> System:
        """Return the system of two cities."""
        past = {f'x[-{step}]': 0.0 for step in range(1, MAX_RECOVERY + 1)}
        params = {'a': self.a, 'recovery': self.recovery, 'e': self.e}
        return System(
            self.label,
            elements=[
                EpidemicCenterElement('first', x=self.first, values=past),
                EpidemicCenterElement('second', x=self.second, values=past),
            ],
            interactions=[
                Interaction(
                    'visits_first',
                    roles={'target': 'first', 'other': 'second'},
                    laws=self._get_next_infected,
                    params=params,
                ),
                Interaction(
                    'visits_second',
                    roles={'target': 'second', 'other': 'first'},
                    laws=self._get_next_infected,
                    params=params,
                ),
            ],
        )
