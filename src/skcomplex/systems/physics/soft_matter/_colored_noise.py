"""Colored noise.

A linear Langevin equation is driven by Ornstein-Uhlenbeck noise of finite correlation time.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import oo, sqrt
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import NoiseLaw, RateLaw
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SDESolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state

COLORED_NOISE_LANGEVIN_SOLVER = SDESolver(dt=0.01)


class ColoredNoiseParticleElement(Element):
    """Particles with the velocities `v`, driven by the noise `xi`.

    Args:
        label:
            The label of the particles.

        v:
            The initial velocity, one per particle or shared.

        xi:
            The initial noise, one per particle or shared.

        n_members:
            The number of particles, or `None` for one.

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import ColoredNoiseParticleElement
        >>> ColoredNoiseParticleElement('particle', xi=0.5).xi
        0.5
    """

    def __init__(self, label: str, *, v: object = 0.0, xi: object = 0.0, n_members: int | None = None) -> None:
        super().__init__(label, n_members=n_members)
        self.v = v
        self.xi = xi


class ColoredNoiseInteraction(Interaction):
    """Friction and Ornstein-Uhlenbeck noise `xi` of finite correlation time on the velocity `v`.

    The velocity follows `dv/dt = -gamma v + xi` and the noise `tau dxi = -xi dt + sqrt(2 D) dW`. It is a colloid in an
    active bath, or a particle pushed by a fluctuating field with a memory.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particles.

        gamma:
            The friction coefficient.

        D:
            The noise intensity.

        tau:
            The correlation time of the noise.

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import ColoredNoiseInteraction
        >>> ColoredNoiseInteraction('langevin', target='particles', tau=0.5).tau
        0.5
    """

    _law_classes = (RateLaw, NoiseLaw)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        gamma: Annotated[float, RealSet.open(0, oo)] = 1.0,
        D: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        tau: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.gamma = gamma
        self.D = D
        self.tau = tau

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rates of the velocity and the noise of the target, and the noise of the noise.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s, t = context, context.t
        v, xi = s.target.v, s.target.xi
        self.laws_ = [
            RateLaw(v.diff(t), -s.gamma * v + xi),
            RateLaw(xi.diff(t), -xi / s.tau),
            NoiseLaw(xi, sqrt(2 * s.D) / s.tau),
        ]


class ColoredNoiseLangevinSystem(BaseSystem):
    """Particles whose velocity is driven by Ornstein-Uhlenbeck noise `xi`.

    The velocity follows `dv/dt = -gamma v + xi`.

    The noise follows `tau dxi = -xi dt + sqrt(2 D) dW`, so its correlation is `<xi(t) xi(t')> = D / tau exp(-|t - t'| /
    tau)`, and it tends to the white noise of intensity `2 D` as `tau` goes to 0. The stationary velocity variance is
    `<v^2> = D / (gamma (1 + gamma tau))`, which is `D / gamma` in the white noise limit. The velocities start at 0 and
    the noise starts in its stationary state. Solver steps must be short against `tau`. The system has the velocities
    `particles.v` and the noise `particles.xi`.

    `simulate()` runs to time 50 in frames 0.1 apart by default.

    Args:
        n_particles:
            The number of independent particles.

        gamma:
            The friction coefficient.

        D:
            The noise intensity.

        tau:
            The correlation time of the noise.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial noise values.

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
        - Bertin 2021
        - Hänggi and Jung 1995

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import ColoredNoiseLangevinSystem
        >>> ColoredNoiseLangevinSystem(n_particles=10, tau=0.5).prepare().system_.interactions[0].tau
        0.5
    """

    _horizon = np.arange(501) * 0.1

    _topics = ('noise', 'sde', 'colored noise', 'langevin equation')

    def __init__(
        self,
        *,
        n_particles: int = 500,
        gamma: float = 1.0,
        D: float = 1.0,
        tau: float = 1.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = COLORED_NOISE_LANGEVIN_SOLVER,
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
        self.n_particles = n_particles
        self.gamma = gamma
        self.D = D
        self.tau = tau

    def _build_system(self) -> System:
        """Return the system of particles whose velocity is driven by Ornstein-Uhlenbeck noise."""
        noise = check_random_state(self.random_state).normal(0.0, math.sqrt(self.D / self.tau), self.n_particles)
        return System(
            self.label,
            elements=[ColoredNoiseParticleElement('particles', xi=noise, n_members=self.n_particles)],
            interactions=[
                ColoredNoiseInteraction('langevin', target='particles', gamma=self.gamma, D=self.D, tau=self.tau),
            ],
        )
