"""Intermittency.

Multiplicative noise drives a variable across a bifurcation in bursts.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import oo, sqrt
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, NoiseLaw, RateLaw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SDESolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role

ON_OFF_INTERMITTENCY_SOLVER = SDESolver(method='heun', dt=0.01)


class IntermittentVariableElement(Element):
    """Positive variables `x`, one per realization.

    Args:
        label:
            The label of the variables.

        x:
            The initial value, positive, one per realization or shared.

        n_members:
            The number of realizations, or `None` for one.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import IntermittentVariableElement
        >>> IntermittentVariableElement('variable', x=0.2).x
        0.2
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


class IntermittencyInteraction(Interaction):
    """The drive of a positive variable across the bifurcation at `epsilon = 0` by a multiplicative noise.

    The variable follows `dx = (epsilon x - x³) dt + sqrt(2 D) x dW` in the Stratonovich convention.

    Args:
        label:
            The label of the interaction.

        target:
            The variables the drive moves.

        epsilon:
            The control parameter, the distance from the bifurcation.

        D:
            The noise intensity, positive.

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import IntermittencyInteraction
        >>> IntermittencyInteraction('drift', target='variables', D=0.2).D
        0.2
    """

    _law_classes = (RateLaw, NoiseLaw)

    def __init__(self, label: str, *, target: Role = 'variables', epsilon: float = 0.0, D: float = 0.5) -> None:
        super().__init__(label)
        self.target = target
        self.epsilon = epsilon
        self.D = D

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drift and the multiplicative noise of the variable as the laws.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        x = context.target.x
        self.laws_: list[BaseLaw] = [
            RateLaw(x, context.epsilon * x - x**3),
            NoiseLaw(x, sqrt(2 * context.D) * x, convention='stratonovich'),
        ]


class OnOffIntermittencySystem(BaseSystem):
    """Stochastic on-off intermittency, `dx/dt = (epsilon + xi) x - x^3`.

    The noise `xi` is Stratonovich white noise.

    The noise has the correlation `<xi(t) xi(t')> = 2 D delta(t - t')`. The variable `y = ln x` diffuses freely while
    `x` is small and is pushed back by `-exp(2 y)` once `x` grows, so near the bifurcation `epsilon = 0` the variable
    rests close to 0 for long laminar phases, whose durations are distributed as `tau^(-3/2)`, between bursts where `x`
    is of order 1. For `epsilon > 0` the power law is cut off beyond durations of order `D / epsilon^2`. The system has
    the values `variables.x`.

    `simulate()` runs to time 500 in frames 0.1 apart by default.

    Args:
        n_realizations:
            The number of independent realizations.

        epsilon:
            The control parameter, the distance from the bifurcation.

        D:
            The noise intensity.

        x:
            The initial value of every realization.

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
        - Bertin 2021
        - Platt, Spiegel, and Tresser 1993
        - Heagy, Platt, and Hammel 1994

    Examples:
        >>> from skcomplex.systems.mathematics.stochastic_processes import OnOffIntermittencySystem
        >>> OnOffIntermittencySystem(n_realizations=5).prepare().system_.elements[0].n_members
        5
    """

    _horizon = np.arange(5001) * 0.1

    _topics = ('noise', 'sde', 'multiplicative noise', 'intermittency', 'bifurcation')

    def __init__(
        self,
        *,
        n_realizations: int = 20,
        epsilon: float = 0.0,
        D: float = 0.5,
        x: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = ON_OFF_INTERMITTENCY_SOLVER,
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
        self.n_realizations = n_realizations
        self.epsilon = epsilon
        self.D = D
        self.x = x

    def _build_system(self) -> System:
        """Return the system of the variables and their drive."""
        return System(
            self.label,
            elements=[IntermittentVariableElement('variables', x=self.x, n_members=self.n_realizations)],
            interactions=[IntermittencyInteraction('drift', target='variables', epsilon=self.epsilon, D=self.D)],
        )
