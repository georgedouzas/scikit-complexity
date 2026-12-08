"""Stochastic process systems of power laws.

The power laws come from exponential growth observed at random times.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, JumpLaw, RateLaw
from ....core.components.laws.utils import draw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, RungeKuttaSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role

EXPONENTIAL_GROWTH_AT_RANDOM_TIMES_SOLVER = RungeKuttaSolver(dt=0.01)


class ObservedGrowthElement(Element):
    """Quantities `x` that grow, one per sample.

    Args:
        label:
            The label of the samples.

        x:
            The initial value, positive, one per sample or shared.

        n_members:
            The number of samples, or `None` for one.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import ObservedGrowthElement
        >>> ObservedGrowthElement('growth', x=2.0).x
        2.0
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.open(0, oo)] = 1.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.x = x


class ObservedGrowthInteraction(Interaction):
    """The exponential growth of a quantity that is observed and restarted at exponentially distributed times.

    The quantity follows `x' = mu x` from `x0`, and after a waiting time drawn from the exponential distribution of rate
    `lam` it is observed and starts again from `x0`.

    Args:
        label:
            The label of the interaction.

        target:
            The samples that grow.

        x0:
            The value every growth starts from.

        mu:
            The growth rate.

        lam:
            The rate of the observation times.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import ObservedGrowthInteraction
        >>> ObservedGrowthInteraction('growth', target='samples', lam=2.0).lam
        2.0
    """

    _law_classes = (JumpLaw, RateLaw)

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'samples',
        x0: float = 1.0,
        mu: float = 1.0,
        lam: float = 1.5,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.x0 = x0
        self.mu = mu
        self.lam = lam

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the growth and the restart at the observation times as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x = context.target.x
        waiting = draw('wait', 'expon', scale=1 / context.lam)
        self.laws_: list[BaseLaw] = [
            RateLaw(x, context.mu * x),
            JumpLaw(waiting=waiting, reset={x: context.x0}, label='observations'),
        ]


class ExponentialGrowthAtRandomTimesSystem(BaseSystem):
    """Exponential growth observed at exponentially distributed times.

    The observed values follow a power law.

    Every sample grows as `x0 exp(mu t)` and is observed and restarted after a waiting time drawn from the exponential
    distribution of rate `lam`. The observed values, and the values of the samples at any later time, follow the power
    law `p(x) ~ x^(-lam / mu - 1)` (Thurner et al. 2018, section 3.3.6.1, after Reed and Hughes 2002). The system has
    the group `samples` of state `x` and the observations `samples.observations`.

    `simulate()` runs to time 20 in frames 1 apart by default.

    Args:
        n_samples:
            The number of independent samples.

        mu:
            The growth rate.

        lam:
            The rate of the observation times.

        x0:
            The value every growth starts from.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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
            The solver of the problem, by default the one tuned for the system, or `'auto'` for the one the system
            chooses.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Reed and Hughes 2002
        - Thurner et al. 2018

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import ExponentialGrowthAtRandomTimesSystem
        >>> ExponentialGrowthAtRandomTimesSystem(n_samples=10).prepare().system_.elements[0].n_members
        10
    """

    _horizon = np.arange(21.0)

    _topics = ('power law', 'renewal', 'exponential growth', 'random observation')

    def __init__(
        self,
        *,
        n_samples: int = 2000,
        mu: float = 1.0,
        lam: float = 1.5,
        x0: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = EXPONENTIAL_GROWTH_AT_RANDOM_TIMES_SOLVER,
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
        self.n_samples = n_samples
        self.mu = mu
        self.lam = lam
        self.x0 = x0

    def _build_system(self) -> System:
        """Return the system of the samples and their growth."""
        growth = ObservedGrowthInteraction('growth', target='samples', x0=self.x0, mu=self.mu, lam=self.lam)
        return System(
            self.label,
            elements=[ObservedGrowthElement('samples', x=self.x0, n_members=self.n_samples)],
            interactions=[growth],
        )
