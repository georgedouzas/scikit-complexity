"""
# On-off flashing ratchet

Without any net force, the particles in the flashing sawtooth potential drift to the right: each time the potential
switches off they spread, and each time it switches back on more of them slide forward over the near maximum than
backward over the far one, so their positions climb from well to well.
"""

# %%
# The example builds `FlashingRatchetSystem` with 20 particles in a sawtooth of unit period and height that rises
# over a tenth of its period, at `kT = 0.05`, switched on and off at the rate 1, and simulates it for 60 time units. The
# observer saves every frame with the default blueprint, whose primary view holds the positions of the particles.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import SR, oo, vector
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.particles import FrictionNoiseInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import mod, series, where
from skcomplex.components.spaces import ContinuousSpace
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, Element, Interaction, System
from skcomplex.types import Observable, Role, check_random_state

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
    """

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
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, x = context, context.get_value(f'{self.target}.x')
        times = (0.0, *self.switches)
        on = series(s.get_value('time'), times, [float(index % 2 == 0) for index in range(len(times))], 'previous')
        rise = s.get_value('asymmetry') * s.get_value('L')
        force = on * where(
            mod(x[0], s.get_value('L')) < rise,
            -s.get_value('barrier') / rise,
            s.get_value('barrier') / (s.get_value('L') - rise),
        )
        self.laws_ = [DynamicLaw(target=x, rate=vector(SR, [force / s.get_value(f'{self.friction}.gamma')]))]


class FlashingRatchetSystem(BaseSystem):
    """The on-off flashing ratchet.

    Brownian particles move in a sawtooth potential switched on and off at random.

    The potential switches at the rate `rate`, so on and off phases last `1 / rate` on average. While it is off the
    particles diffuse freely, and while it is on they slide to the minima of the sawtooth. A potential that rises over a
    short fraction `asymmetry` of its period sends more particles over its near maximum than over its far one, so the
    particles drift with a mean velocity of the sign of `0.5 - asymmetry`, and a symmetric potential gives no current.
    The switching times are drawn once, as a Poisson process over `duration` shared by every particle. The particles
    start at the minimum at the origin. The system has the positions `particles.x`.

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
    """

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
            states={'x': np.zeros((self.n_particles, 1))},
            constants={'n_members': self.n_particles},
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
            components=[particles, sawtooth, bath],
            space=ContinuousSpace(n_dim=1),
        )


SYSTEM = 'flashing_ratchet'

system = FlashingRatchetSystem(n_particles=20, asymmetry=0.1, rate=1.0, duration=60.0, random_state=0)
system.set_params(solver=SDESolver(dt=0.004))
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(241) * 0.25)

# %%
# Current against the asymmetry and the switching rate
# ----------------------------------------------------
# A symmetric sawtooth, `asymmetry = 0.5`, gives no current, and the current takes the sign of `0.5 - asymmetry`, so
# mirrored sawtooths drive opposite currents of the same size. The current vanishes for slow switching, where the
# particles equilibrate in both phases and every cycle is rare, and for fast switching, where they cannot relax into
# the wells, so it should peak at an intermediate rate. The error bars are three standard errors of the mean velocity
# of 200 particles.


def measure_current(asymmetry, rate, duration):
    run = FlashingRatchetSystem(n_particles=200, asymmetry=asymmetry, rate=rate, duration=duration, random_state=1)
    run.set_params(solver=SDESolver(dt=0.004))
    positions = run.set_params(random_state=2).prepare().simulate(horizon=np.arange(0.0, duration + 1.0 / 2, 1.0))
    velocities = positions.get_values('particles.x')[-1, :, 0] / duration
    return velocities.mean(), 3 * velocities.std() / np.sqrt(velocities.size)


asymmetries = np.array([0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9])
by_asymmetry = np.array([measure_current(asymmetry, 1.0, 40.0) for asymmetry in asymmetries])
rates = np.array([0.25, 1.0, 4.0, 16.0, 64.0])
by_rate = np.array([measure_current(0.1, rate, min(40.0, 120.0 / rate)) for rate in rates])

fig, (sign, optimum) = plt.subplots(1, 2, figsize=(10, 4))
sign.errorbar(asymmetries, by_asymmetry[:, 0], yerr=by_asymmetry[:, 1], fmt='o')
sign.axhline(0.0, color='grey', linestyle='--')
sign.axvline(0.5, color='grey', linestyle=':', label='symmetric sawtooth')
sign.set_xlabel('asymmetry of the sawtooth')
sign.set_ylabel('mean velocity')
sign.set_title('The current follows the asymmetry')
sign.legend()
optimum.errorbar(rates, by_rate[:, 0], yerr=by_rate[:, 1], fmt='o-')
optimum.set_xscale('log')
optimum.set_xticks(rates, [f'{rate:g}' for rate in rates])
optimum.minorticks_off()
optimum.set_xlabel('switching rate')
optimum.set_ylabel('mean velocity')
optimum.set_title('An optimal switching rate')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, an asymmetric sawtooth drives a current of the sign of its
# asymmetry and a symmetric one none.

check_system(FlashingRatchetSystem(n_particles=20, asymmetry=0.1, rate=1.0, duration=60.0, random_state=0))

STANDARD_ERRORS = 3

# Check that an asymmetric sawtooth drives a current of the sign of its asymmetry and a symmetric one none.
currents = []
for asymmetry in (0.1, 0.5):
    system = FlashingRatchetSystem(n_particles=300, asymmetry=asymmetry, rate=1.0, duration=40.0, random_state=1)
    system.set_params(solver=SDESolver(dt=0.004))
    trajectory = system.set_params(random_state=0).prepare().simulate(horizon=np.arange(41.0))
    velocities = trajectory.get_values('particles.x')[-1, :, 0] / 40
    currents.append((velocities.mean(), velocities.std() / math.sqrt(velocities.size)))
(asymmetric, asymmetric_error), (symmetric, symmetric_error) = currents
assert np.sign(asymmetric) == np.sign(0.5 - 0.1)
assert abs(asymmetric) > STANDARD_ERRORS * asymmetric_error
assert abs(symmetric) < STANDARD_ERRORS * symmetric_error
