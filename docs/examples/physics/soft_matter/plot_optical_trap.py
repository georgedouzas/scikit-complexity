"""
# Optical trap

A focused laser beam pulls a colloidal bead towards its focus with a nearly harmonic force, while thermal kicks push it
around. A trap that is four times stiffer along one axis than along the other holds the beads in an elongated cloud,
wider along the soft axis. The view shows 500 independent beads released at the focus, filling the elliptical
thermal cloud of the trap.
"""

# %%
# The example builds `OpticalTrapSystem` with stiffnesses `k = (1, 0.25)`, friction `gamma = 1`, and thermal
# energy `kT = 1`. The Euler-Maruyama stepper takes steps of 0.01 and the observer saves every frame of 0.1 with the
# default blueprint, whose primary view shows the beads.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import SR, oo, sin, vector
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.particles import FrictionNoiseInteraction
from skcomplex.core.analysis import distribution
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.components.laws.utils import pulse_train
from skcomplex.core.components.spaces import ContinuousSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SDESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role

SDE_SOLVER = SDESolver(dt=0.01)


class OpticalTrapInteraction(Interaction):
    """Harmonic optical trap on overdamped particles.

    The potential is `sum_d k_d (x_d - c_d(t))^2 / 2` over every axis.

    The center oscillates as `c(t) = amplitude sin(2 pi frequency t)`, and a blinking trap is on for the first
    `duty` fraction of every `blink_period` and off for the rest. The force divides by the friction `gamma` of the
    particles, which the interaction `friction` holds, such as a `FrictionNoiseInteraction`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particles, whose positions are `x`.

        k:
            The stiffness along every axis.

        amplitude:
            The amplitude of the oscillation of the center along every axis.

        frequency:
            The frequency of the oscillation of the center.

        blink_period:
            The period of a blinking trap, or `None` for a trap that is always on.

        duty:
            The fraction of every blinking period during which the trap is on.

        friction:
            The label of the interaction that holds the friction `gamma` of the particles.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        k: Sequence[float] = (1.0,),
        amplitude: Sequence[float] = (0.0,),
        frequency: Annotated[float, RealSet.closed_open(0, oo)] = 0.0,
        blink_period: float | None = None,
        duty: float = 0.5,
        friction: str = 'bath',
    ) -> None:
        super().__init__(label)
        self.target = target
        self.k = k
        self.amplitude = amplitude
        self.frequency = frequency
        self.blink_period = blink_period
        self.duty = duty
        self.friction = friction

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drift of the positions of the target towards the center of the trap.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s, t = context, context.t
        x, gamma = s.target.x, getattr(s, self.friction).gamma
        wave = sin(2 * math.pi * s.frequency * t)
        on = 1 if self.blink_period is None else pulse_train(t, self.blink_period, self.duty * self.blink_period)
        rates = [
            -on * stiffness * (item - shift * wave) / gamma
            for stiffness, item, shift in zip(self.k, x, self.amplitude, strict=True)
        ]
        self.laws_ = [RateLaw(x, vector(SR, rates))]


class OpticalTrapSystem(BaseSystem):
    """Overdamped particles in a harmonic optical trap.

    The trap is still, oscillating, or blinking.

    In a still trap every coordinate is normal with variance `kT / k` and relaxes in the time `gamma / k`. The system
    has the positions `beads.x`.

    Args:
        n_particles:
            The number of independent particles.

        k:
            The stiffness along each axis.

        gamma:
            The friction coefficient.

        kT:
            The thermal energy.

        amplitude:
            The amplitude of the oscillation of the center along each axis.

        frequency:
            The frequency of the oscillation of the center.

        blink_period:
            The period of a blinking trap, or `None` for a trap that is always on.

        duty:
            The fraction of every blinking period during which the trap is on.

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
        - Argun et al. 2021
        - Ashkin et al. 1986
        - Jones, Maragò, and Volpe 2015
    """

    _topics = ('brownian motion', 'sde', 'optical tweezers', 'forcing')

    def __init__(
        self,
        *,
        n_particles: int = 200,
        k: Sequence[float] = (1.0, 0.25),
        gamma: float = 1.0,
        kT: float = 1.0,
        amplitude: Sequence[float] = (0.0, 0.0),
        frequency: float = 0.0,
        blink_period: float | None = None,
        duty: float = 0.5,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = SDE_SOLVER,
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
        self.k = k
        self.gamma = gamma
        self.kT = kT
        self.amplitude = amplitude
        self.frequency = frequency
        self.blink_period = blink_period
        self.duty = duty

    def _build_system(self) -> System:
        """Return the system of overdamped particles in a harmonic optical trap."""
        n_dim = len(self.k)
        beads = Element(
            'beads',
            values={'x': np.zeros((self.n_particles, n_dim))},
            n_members=self.n_particles,
        )
        trap = OpticalTrapInteraction(
            'tweezers',
            target='beads',
            k=list(self.k),
            amplitude=list(self.amplitude),
            frequency=self.frequency,
            blink_period=self.blink_period,
            duty=self.duty,
        )
        bath = FrictionNoiseInteraction('bath', target='beads', temperature=self.kT, gamma=self.gamma)
        return System(
            self.label,
            elements=[beads],
            interactions=[trap, bath],
            space=ContinuousSpace(n_dim=n_dim),
        )


SYSTEM = 'optical_trap'

system = OpticalTrapSystem(n_particles=500, k=(1.0, 0.25), random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
solver = SDESolver(dt=0.01)
trajectory = system.set_params(solver=solver).prepare().simulate(observers=[observer], horizon=np.arange(251) * 0.1)

# %%
# Equipartition calibrates the trap
# ---------------------------------
# In equilibrium each coordinate is Gaussian with variance `kT / k`, the equipartition theorem that experiments use
# to calibrate the stiffness of optical tweezers. Pooled over the beads and the frames after the relaxation time
# `gamma / k = 4` of the soft axis, the positions along each axis should follow these Gaussians, twice as wide along
# the soft axis.

positions = trajectory.get_values('beads.x')[150:]
fig, ax = plt.subplots(figsize=(7, 4))
for axis, (stiffness, color) in enumerate(((1.0, 'tab:blue'), (0.25, 'tab:orange'))):
    values = positions[..., axis].ravel()
    histogram = distribution(values, kind='histogram', kind_params={'bins': 40})
    edges, density = histogram.edges, histogram.density
    grid = np.linspace(edges[0], edges[-1], 200)
    ax.stairs(density, edges, color=color, label=f'axis {axis}, measured k = {1 / values.var():.2f}')
    gaussian = np.sqrt(stiffness / (2 * np.pi)) * np.exp(-stiffness * grid**2 / 2)
    ax.plot(grid, gaussian, color=color, linestyle='--', label=f'Gaussian of variance kT / {stiffness}')
ax.set_xlabel('position')
ax.set_ylabel('probability density')
ax.set_title('Positions in a trap of stiffnesses 1 and 0.25')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, trapped particles have the thermal variance along each axis and
# moving traps run, and the friction noise of `shared.physics.particles` spreads free beads as `2 temperature t /
# gamma`.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(OpticalTrapSystem(n_particles=500, k=(1.0, 0.25), random_state=0))

# Check that trapped particles have the variance `kT / k` along each axis, and that moving traps run.
system = OpticalTrapSystem(n_particles=1000).set_params(solver=SDESolver(dt=0.01), random_state=0).prepare()
trajectory = system.simulate(horizon=np.arange(31.0))
positions = trajectory.get_values('beads.x')[10:]
np.testing.assert_allclose(positions[..., 0].var(), 1.0, rtol=0.1)
np.testing.assert_allclose(positions[..., 1].var(), 4.0, rtol=0.1)
blinking = OpticalTrapSystem(n_particles=100, blink_period=4.0, amplitude=(1.0, 0.0), frequency=0.1, random_state=0)
moving = blinking.prepare().simulate(horizon=np.arange(11.0))
assert np.isfinite(moving.get_values('beads.x')).all()

# Check that beads in a plane spread with the variance `2 temperature t / gamma` along each axis.
beads = Element('beads', values={'x': np.zeros((4000, 2))}, n_members=4000)
bath = FrictionNoiseInteraction('bath', target='beads', temperature=2.0, gamma=4.0)
solver = SDESolver(dt=0.05)
system = System(
    elements=[beads],
    interactions=[bath],
    space=ContinuousSpace(n_dim=2),
    solver=solver,
    random_state=0,
).prepare()
positions = system.simulate(horizon=_horizon(5, 5)).get_values('beads.x')[-1]
np.testing.assert_allclose(positions.var(axis=0), [5.0, 5.0], rtol=0.1)
