"""Driven Brownian particles in periodic potentials.

The module covers tilted washboards and flashing ratchets.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import SR, oo, sin, vector
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import RateLaw
from ....core.components.laws.utils import mod, series, where
from ....core.components.spaces import ContinuousSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SDESolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state
from ..common.particles import FrictionNoiseInteraction

TILTED_PERIODIC_POTENTIAL_SOLVER = SDESolver(dt=0.005)
FLASHING_RATCHET_SOLVER = SDESolver(dt=0.002)


class FlashingSawtoothInteraction(Interaction):
    """Sawtooth potential on overdamped particles on a line.

    The potential is turned on and off at given times.

    Its force is the rate of the position, divided by the friction `gamma` of the particles, which the interaction
    `friction` holds.

    The potential of period `L` has a minimum at every multiple of `L`, rises linearly by `barrier` over the fraction
    `asymmetry` of the period, and falls back over the rest. It is on from time 0 to the first of the `switches`, off
    until the next one, and so on, and it keeps its state after the last one.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particles, whose positions are `x`.

        barrier:
            The height of the sawtooth.

        L:
            The period of the sawtooth.

        asymmetry:
            The fraction of the period over which the potential rises, 0.5 for a symmetric potential.

        switches:
            The increasing times at which the potential turns off and on in turn.

        friction:
            The label of the interaction that holds the friction `gamma` of the particles, such as a
            `FrictionNoiseInteraction`.

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import FlashingSawtoothInteraction
        >>> FlashingSawtoothInteraction('ratchet', target='beads', switches=(1.0, 2.5)).switches
        (1.0, 2.5)
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        barrier: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        L: Annotated[float, RealSet.open(0, oo)] = 1.0,
        asymmetry: Annotated[float, RealSet.open(0, oo)] = 0.1,
        switches: tuple[float, ...] = (),
        friction: str = 'bath',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.barrier = barrier
        self.L = L
        self.asymmetry = asymmetry
        self.switches = switches
        self.friction = friction

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drift of the positions of the target by the force of the sawtooth while it is on.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s, x = context, context.target.x
        times = (0.0, *self.switches)
        on = series(s.t, times, [float(index % 2 == 0) for index in range(len(times))], 'previous')
        rise = s.asymmetry * s.L
        force = on * where(mod(x[0], s.L) < rise, -s.barrier / rise, s.barrier / (s.L - rise))
        self.laws_ = [RateLaw(x, vector(SR, [force / getattr(s, self.friction).gamma]))]


class TiltedWashboardInteraction(Interaction):
    """Tilted periodic potential `U(x) - f x` on overdamped particles on a line.

    The periodic part is `U(x) = U0 cos(2 pi x / L)`.

    The force divides by the friction `gamma` of the particles, which the interaction `friction` holds.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particles, whose positions are `x`.

        U0:
            The amplitude of the periodic potential, half its barrier height.

        L:
            The period of the potential.

        f:
            The constant non-conservative force that tilts the potential.

        friction:
            The label of the interaction that holds the friction `gamma` of the particles, such as a
            `FrictionNoiseInteraction`.

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import TiltedWashboardInteraction
        >>> TiltedWashboardInteraction('washboard', target='beads', f=0.5).f
        0.5
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        U0: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        L: Annotated[float, RealSet.open(0, oo)] = 1.0,
        f: float = 0.0,
        friction: str = 'bath',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.U0 = U0
        self.L = L
        self.f = f
        self.friction = friction

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drift of the positions of the target down the tilted potential `U0 cos(2 pi x / L) - f x`.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s, x = context, context.target.x
        force = 2 * math.pi * s.U0 / s.L * sin(2 * math.pi * x[0] / s.L) + s.f
        self.laws_ = [RateLaw(x, vector(SR, [force / getattr(s, self.friction).gamma]))]


class TiltedPeriodicPotentialSystem(BaseSystem):
    """Overdamped particles in a tilted periodic potential.

    The potential is `V(x) = U0 cos(2 pi x / L) - f x`.

    The force `f` breaks the left and right symmetry, so the particles reach a nonequilibrium steady state with a
    uniform probability current `J`. Their mean velocity is `J L = L (1 - exp(-f L / kT)) / int_0^L dx int_0^L dy
    exp((V(x) - V(x - y)) / kT) kT / gamma`, which is `f / gamma` without the potential and exponentially small in the
    barrier for a weak force. The particles start at the origin. The system has the positions `particles.x`.

    `simulate()` runs to time 50 in frames 0.25 apart by default.

    Args:
        n_particles:
            The number of independent particles.

        f:
            The constant force that tilts the potential.

        U0:
            The amplitude of the periodic potential.

        L:
            The period of the potential.

        gamma:
            The friction coefficient.

        kT:
            The thermal energy.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Risken 1996
        - Reimann 2002

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import TiltedPeriodicPotentialSystem
        >>> TiltedPeriodicPotentialSystem(n_particles=10, f=2.0).prepare().system_.interactions[0].f
        2.0
    """

    _horizon = np.arange(201) * 0.25

    _topics = ('brownian motion', 'sde', 'nonequilibrium steady state', 'current')

    def __init__(
        self,
        *,
        n_particles: int = 500,
        f: float = 1.0,
        U0: float = 0.5,
        L: float = 1.0,
        gamma: float = 1.0,
        kT: float = 0.5,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = TILTED_PERIODIC_POTENTIAL_SOLVER,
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
        self.f = f
        self.U0 = U0
        self.L = L
        self.gamma = gamma
        self.kT = kT

    def _build_system(self) -> System:
        """Return the system of overdamped particles in a tilted periodic potential."""
        particles = Element(
            'particles',
            values={'x': np.zeros((self.n_particles, 1))},
            n_members=self.n_particles,
        )
        washboard = TiltedWashboardInteraction('washboard', target='particles', U0=self.U0, L=self.L, f=self.f)
        bath = FrictionNoiseInteraction('bath', target='particles', temperature=self.kT, gamma=self.gamma)
        return System(
            self.label,
            elements=[particles],
            interactions=[washboard, bath],
            space=ContinuousSpace(n_dim=1),
        )


class FlashingRatchetSystem(BaseSystem):
    """The on-off flashing ratchet.

    Brownian particles move in a sawtooth potential switched on and off at random.

    The potential switches at the rate `rate`, so on and off phases last `1 / rate` on average. While it is off the
    particles diffuse freely, and while it is on they slide to the minima of the sawtooth. A potential that rises over a
    short fraction `asymmetry` of its period sends more particles over its near maximum than over its far one, so the
    particles drift with a mean velocity of the sign of `0.5 - asymmetry`, and a symmetric potential gives no current.
    The switching times are drawn once, as a Poisson process over `duration` shared by every particle. The particles
    start at the minimum at the origin. The system has the positions `particles.x`.

    `simulate()` runs to time 100 in frames 0.5 apart by default.

    Args:
        n_particles:
            The number of independent particles.

        barrier:
            The height of the sawtooth.

        asymmetry:
            The fraction of the period over which the potential rises, 0.5 for a symmetric potential.

        L:
            The period of the sawtooth.

        rate:
            The rate at which the potential switches.

        duration:
            The time span of the drawn switching times.

        gamma:
            The friction coefficient.

        kT:
            The thermal energy.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the switching times.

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
        - Ajdari and Prost 1992
        - Reimann 2002

    Examples:
        >>> from skcomplex.systems.physics.soft_matter import FlashingRatchetSystem
        >>> system = FlashingRatchetSystem(n_particles=10, rate=2.0, duration=5.0).prepare().system_
        >>> len(system.interactions[0].switches) > 0
        True
    """

    _horizon = np.arange(201) * 0.5

    _topics = ('brownian motion', 'sde', 'ratchet', 'nonequilibrium steady state', 'current')

    def __init__(
        self,
        *,
        n_particles: int = 500,
        barrier: float = 1.0,
        asymmetry: float = 0.1,
        L: float = 1.0,
        rate: float = 1.0,
        duration: float = 100.0,
        gamma: float = 1.0,
        kT: float = 0.05,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = FLASHING_RATCHET_SOLVER,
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
        self.barrier = barrier
        self.asymmetry = asymmetry
        self.L = L
        self.rate = rate
        self.duration = duration
        self.gamma = gamma
        self.kT = kT

    def _build_system(self) -> System:
        """Return the system of Brownian particles in a sawtooth potential switched at random times."""
        rng = check_random_state(self.random_state)
        times = np.cumsum(rng.exponential(1 / self.rate, int(2 * self.rate * self.duration) + 10))
        particles = Element(
            'particles',
            values={'x': np.zeros((self.n_particles, 1))},
            n_members=self.n_particles,
        )
        sawtooth = FlashingSawtoothInteraction(
            'sawtooth',
            target='particles',
            barrier=self.barrier,
            L=self.L,
            asymmetry=self.asymmetry,
            switches=tuple(float(time) for time in times[times < self.duration]),
        )
        bath = FrictionNoiseInteraction('bath', target='particles', temperature=self.kT, gamma=self.gamma)
        return System(
            self.label,
            elements=[particles],
            interactions=[sawtooth, bath],
            space=ContinuousSpace(n_dim=1),
        )
