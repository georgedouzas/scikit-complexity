"""Jensen's coupled populations that lose the stability of their steady state.

They lose it from within.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import exp, oo, sqrt
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import UpdateLaw
from ....core.components.laws.utils import clip, draw, where
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role


class UnstablePopulationsElement(Element):
    """Resident population `x` and invading population `y`.

    Args:
        label:
            The label of the populations.

        x:
            The initial resident population.

        y:
            The initial invading population.

    Examples:
        >>> from skcomplex.systems.biology.ecology import UnstablePopulationsElement
        >>> UnstablePopulationsElement('populations').x
        1.1
    """

    def __init__(
        self,
        label: str,
        *,
        x: Annotated[float, RealSet.closed_open(0, oo)] = 1.1,
        y: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
    ) -> None:
        super().__init__(label)
        self.x = x
        self.y = y


class ResidentMapInteraction(Interaction):
    """Jensen's map of a resident population damped by an invader, equation (13.3).

    At every step `x ← [x - eta (x - X)] exp(-alpha y) + √x sigma chi`, an Ornstein-Uhlenbeck step damped by the
    invader `y`. The noise `chi` is a standard normal value, scaled by the square root of the population size as in
    birth and death processes, and the size is cut at 0.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the populations, with the resident `x` and the invader `y`.

        eta:
            The restoring rate `eta` of the resident population.

        mean:
            The level `X` the resident population returns to.

        alpha:
            The suppression `alpha` of the resident population by the invader.

        sigma:
            The amplitude `sigma` of the noise.

    Examples:
        >>> from skcomplex.systems.biology.ecology import ResidentMapInteraction
        >>> ResidentMapInteraction('resident', target='populations').eta
        0.1
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        eta: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        mean: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        alpha: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        sigma: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.eta = eta
        self.mean = mean
        self.alpha = alpha
        self.sigma = sigma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the map of the resident population.

        Args:
            context:
                The namespace of the populations, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        x, y = s.target.x, s.target.y
        resident = (x - s.eta * (x - s.mean)) * exp(-s.alpha * y) + sqrt(x) * s.sigma * draw('chi_x', 'norm')
        self.laws_ = [UpdateLaw(x, clip(resident, low=0))]


class InvaderMapInteraction(Interaction):
    """Jensen's map of an invading population fed by mutations of a resident, equation (13.4).

    With probability `p` a mutation from the resident `x` adds `nu x` to the invader `y`, and otherwise
    `y ← y (1 + beta) + √y sigma chi'`. The noise `chi'` is a standard normal value, scaled by the square root of the
    population size, and the size is cut at 0.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the populations, with the resident `x` and the invader `y`.

        beta:
            The growth rate `beta` of the invader.

        nu:
            The share `nu` of the resident population that a mutation moves to the invader.

        p:
            The probability of a mutation per step.

        sigma:
            The amplitude `sigma` of the noise.

    Examples:
        >>> from skcomplex.systems.biology.ecology import InvaderMapInteraction
        >>> InvaderMapInteraction('invader', target='populations').p
        0.001
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        beta: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        nu: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
        p: Annotated[float, RealSet.closed_open(0, oo)] = 0.001,
        sigma: Annotated[float, RealSet.closed_open(0, oo)] = 0.01,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.beta = beta
        self.nu = nu
        self.p = p
        self.sigma = sigma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the map of the invading population.

        Args:
            context:
                The namespace of the populations, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        x, y = s.target.x, s.target.y
        grown = y * (1 + s.beta) + sqrt(y) * s.sigma * draw('chi_y', 'norm')
        self.laws_ = [UpdateLaw(y, clip(where(draw('mutation', 'bernoulli', p=s.p) > 0, y + s.nu * x, grown), low=0))]


class IntrinsicInstabilitySystem(BaseSystem):
    """Jensen's coupled populations, whose steady state becomes unstable.

    It becomes unstable without a change of the surroundings.

    The resident population fluctuates about its level `X = 1` until a rare mutation seeds the invader. The invader then
    grows by the factor `1 + beta` per step and suppresses the resident, so the trajectory leaves the fixed point `(X,
    0)` along its unstable direction, with eigenvalue `beta`, and the resident declines although no parameter has
    changed. The system has the populations `populations.x` and `populations.y`.

    `simulate()` runs to time 2000 in frames 10 apart by default.

    Args:
        x:
            The initial resident population.

        eta:
            The restoring rate of the resident population.

        alpha:
            The suppression of the resident population by the invader.

        beta:
            The growth rate of the invader.

        nu:
            The share of the resident population that a mutation moves to the invader.

        p:
            The probability of a mutation per step.

        sigma:
            The amplitude of the noise.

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
        - Jensen 2023

    Examples:
        >>> from skcomplex.systems.biology.ecology import IntrinsicInstabilitySystem
        >>> IntrinsicInstabilitySystem().prepare().system_.interactions[1].beta
        0.01
    """

    _horizon = np.arange(201) * 10.0

    _draws = True

    _topics = ('tipping point', 'stochastic', 'discrete map', 'early warning')

    def __init__(
        self,
        *,
        x: float = 1.1,
        eta: float = 0.1,
        alpha: float = 0.01,
        beta: float = 0.01,
        nu: float = 0.01,
        p: float = 0.001,
        sigma: float = 0.01,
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
        self.x = x
        self.eta = eta
        self.alpha = alpha
        self.beta = beta
        self.nu = nu
        self.p = p
        self.sigma = sigma

    def _build_system(self) -> System:
        """Return the system of Jensen's coupled populations."""
        return System(
            self.label,
            elements=[UnstablePopulationsElement('populations', x=self.x)],
            interactions=[
                ResidentMapInteraction(
                    'resident',
                    target='populations',
                    eta=self.eta,
                    alpha=self.alpha,
                    sigma=self.sigma,
                ),
                InvaderMapInteraction(
                    'invader',
                    target='populations',
                    beta=self.beta,
                    nu=self.nu,
                    p=self.p,
                    sigma=self.sigma,
                ),
            ],
        )
