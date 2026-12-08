"""Potential well systems.

The module holds a particle in the one-dimensional well `k x² e^-x`.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import exp, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role
from ..common.particles import InertiaInteraction


class ExponentialWellInteraction(Interaction):
    """Potential `k x² e^-x` on a particle in one dimension.

    The potential has a well at `x = 0` behind a barrier at `x = 2`. The particle of mass `m` follows
    `m x'' = -k (2 x - x²) e^-x`, with the mass of the interaction `inertia`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particle.

        k:
            The strength of the potential.

        inertia:
            The label of the interaction that holds the mass of the particle, such as an `InertiaInteraction`.

    Examples:
        >>> from skcomplex.systems.physics.mechanics import ExponentialWellInteraction
        >>> ExponentialWellInteraction('well', target='particle', k=2.0).k
        2.0
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        k: Annotated[float, RealSet.open(0, oo)] = 2.0,
        inertia: str = 'inertia',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.k = k
        self.inertia = inertia

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the acceleration of the particle, the force `-dU/dx` over its mass.

        Args:
            context:
                The namespace of the particle, the time `t`, and the parameters.
        """
        super()._prepare(context)
        x = context.target.x
        force = -context.k * (2 * x - x**2) * exp(-x)
        self.laws_ = [RateLaw(x.diff(context.t, 2), force / getattr(context, self.inertia).mass)]


class ParticleInAWellSystem(BaseSystem):
    """A particle moving without friction in the potential `U(x) = k x² e^-x`.

    The potential has a stable equilibrium at `x = 0` and an unstable one at `x = 2`, the top of a barrier of height `4
    k e^-2`. A particle in the well with less energy than the barrier oscillates, and one with more escapes to large
    `x`. The system has the particle `particle` and its position `particle.x` in one dimension, and the interaction
    `inertia` holds its mass.

    `simulate()` runs to time 20 in frames 0.05 apart by default.

    Args:
        x:
            The initial position.

        v:
            The initial velocity.

        k:
            The strength of the potential.

        m:
            The mass of the particle.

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
        - Starkovich 2021

    Examples:
        >>> from skcomplex.systems.physics.mechanics import ParticleInAWellSystem
        >>> ParticleInAWellSystem(k=3.0).prepare().system_.interactions[1].k
        3.0
    """

    _horizon = np.arange(401) * 0.05

    _topics = ('mechanics', 'ode', 'potential', 'hamiltonian')

    def __init__(
        self,
        *,
        x: float = 1.0,
        v: float = 0.5,
        k: float = 2.0,
        m: float = 1.0,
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
        self.v = v
        self.k = k
        self.m = m

    def _build_system(self) -> System:
        """Return the system of a particle moving without friction in the potential `U(x) = k x² e^-x`."""
        return System(
            self.label,
            elements=[Element('particle', values={'x': self.x, "x'": self.v})],
            interactions=[
                InertiaInteraction('inertia', target='particle', mass=self.m),
                ExponentialWellInteraction('well', target='particle', k=self.k),
            ],
        )
