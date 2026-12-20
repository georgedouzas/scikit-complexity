"""
# Brownian motion

Particles in a fluid are kicked by the molecules around them and slowed by friction. Over times shorter than the
momentum relaxation time `m / gamma` they keep their thermal velocity and fly ballistically. Over longer times the
kicks randomize their direction and they diffuse. The view shows 500 particles released together at the origin of
the plane, spreading into a round Gaussian cloud.
"""

# %%
# The example builds `BrownianMotionSystem` with inertia, mass `m = 1`, friction `gamma = 1`, and thermal energy
# `kT = 1`, so the momentum relaxation time is 1. The Euler-Maruyama stepper takes steps of 0.005 and the observer
# saves every frame of 0.05 with the default blueprint, whose primary view shows the particles.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import oo, sqrt
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.elements import PointElement
from shared.physics.particles import POINTS, InertiaInteraction, LangevinThermostatInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import NoiseLaw
from skcomplex.core.components.spaces import BaseSpace, ContinuousSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SDESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, PerMember, Role, check_random_state

BROWNIAN_MOTION_SOLVER = SDESolver(dt=0.005)


class BeadElement(PointElement):
    """Bead drawn as a point at its position."""

    _visual = POINTS


class BrownianParticleElement(Element):
    """Overdamped Brownian particle at the position `x`.

    A `ThermalNoiseInteraction` at the thermal energy `temperature` and the friction `gamma` makes it diffuse as
    `dx = sqrt(2 temperature / gamma) dW`.

    Args:
        label:
            The label of the particle or the group.

        x:
            The initial position.

        n_members:
            The number of particles, or `None` for one.

        space:
            The continuous space of the particles, or `None` for none.
    """

    _visual = POINTS

    def __init__(
        self,
        label: str,
        *,
        x: object = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.x = x


class ThermalNoiseInteraction(Interaction):
    """Thermal noise of overdamped particles, the random force `sqrt(2 gamma temperature) dW` over `gamma`.

    The friction `gamma` of every particle and the thermal energy `temperature` belong to the bath, so every
    component of the position diffuses with the coefficient `temperature / gamma`. It is a bead in water, a protein in a
    cell, or a pollen grain under a microscope.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particle or the group.

        state:
            The name of the position of the target.

        temperature:
            The thermal energy of the bath.

        gamma:
            The friction of every particle, or one number for all.
    """

    _law_classes = (NoiseLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        state: str = 'x',
        temperature: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        gamma: Annotated[npt.ArrayLike, PerMember('target'), RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.state = state
        self.temperature = temperature
        self.gamma = gamma

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the noise of the position of the target.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        amplitude = sqrt(2 * context.gamma * context.temperature) / context.gamma
        self.laws_ = [NoiseLaw(getattr(context.target, self.state), amplitude)]


class BrownianMotionSystem(BaseSystem):
    """Free Brownian particles with or without inertia.

    With inertia they follow `m x'' = -gamma x' + sqrt(2 kT gamma) W`.

    With inertia the motion is ballistic, `<x^2> = kT t^2 / m`, below the momentum relaxation time `m / gamma`, and
    diffusive, `<x^2> = 2 kT t / gamma` per axis, above it. Without inertia it is diffusive at every time. The system
    has the positions `beads.x`.

    Args:
        n_particles:
            The number of particles.

        inertial:
            Whether the particles have inertia.

        m:
            The mass, used with inertia.

        gamma:
            The friction coefficient.

        kT:
            The thermal energy.

        n_dim:
            The number of dimensions.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the thermal initial velocities.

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
            The solver of the problem: `'auto'` for Euler-Maruyama with the step 0.005, the name of a solver, or a
            solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Argun et al. 2021
        - Li et al. 2010
        - Volpe and Volpe 2013
    """

    _topics = ('brownian motion', 'sde', 'diffusion', 'inertia')

    def __init__(
        self,
        *,
        n_particles: int = 500,
        inertial: bool = True,
        m: float = 1.0,
        gamma: float = 1.0,
        kT: float = 1.0,
        n_dim: int = 1,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = BROWNIAN_MOTION_SOLVER,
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
        self.inertial = inertial
        self.m = m
        self.gamma = gamma
        self.kT = kT
        self.n_dim = n_dim

    def _build_system(self) -> System:
        """Return free Brownian particles with or without inertia."""
        space = ContinuousSpace(n_dim=self.n_dim)
        start = np.zeros((self.n_particles, self.n_dim))
        if not self.inertial:
            beads = BrownianParticleElement(
                'beads',
                x=start,
                n_members=self.n_particles,
                space=space,
            )
            bath = ThermalNoiseInteraction('bath', target='beads', temperature=self.kT, gamma=self.gamma)
            return System(self.label, elements=[beads], interactions=[bath], space=space)
        velocities = check_random_state(self.random_state).normal(
            0.0,
            math.sqrt(self.kT / self.m),
            (self.n_particles, self.n_dim),
        )
        beads = BeadElement(
            'beads',
            x=start,
            values={"x'": velocities},
            n_members=self.n_particles,
            space=space,
        )
        inertia = InertiaInteraction('inertia', target='beads', mass=self.m)
        bath = LangevinThermostatInteraction('bath', target='beads', temperature=self.kT, gamma=self.gamma)
        return System(self.label, elements=[beads], interactions=[inertia, bath], space=space)


SYSTEM = 'brownian_motion'

solver = SDESolver(dt=0.005)
system = BrownianMotionSystem(n_particles=500, n_dim=2, random_state=0, solver=solver).prepare()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.simulate(horizon=np.arange(201) * 0.05, observers=[observer])

# %%
# From ballistic flight to diffusion
# ----------------------------------
# The Ornstein-Uhlenbeck solution of the Langevin equation gives the mean squared displacement per axis
# `<x^2> = 2 kT / gamma (t - tau (1 - exp(-t / tau)))` with `tau = m / gamma`. It grows as `kT t^2 / m` below `tau`
# and as `2 kT t / gamma` above it, and the measured displacement in the plane, twice the value per axis, should
# follow it across the crossover.

times = trajectory.times[1:]
squared = np.mean(np.sum(trajectory.get_values('beads.x')[1:] ** 2, axis=-1), axis=1)
exact = 2 * 2 * (times - (1 - np.exp(-times)))
fig, ax = plt.subplots(figsize=(7, 4))
ax.loglog(times, squared, 'o', markersize=3, label='trajectory, 500 particles')
ax.loglog(times, exact, color='black', label='Ornstein-Uhlenbeck')
ax.loglog(times, 2 * times**2, ':', color='gray', label='ballistic, 2 kT t^2 / m')
ax.loglog(times, 4 * times, '--', color='gray', label='diffusive, 4 kT t / gamma')
ax.axvline(1.0, color='lightgray', label='m / gamma')
ax.set_ylim(squared.min() / 2, squared.max() * 2)
ax.set_xlabel('time t')
ax.set_ylabel('mean squared displacement in the plane')
ax.set_title('Ballistic below m / gamma, diffusive above')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, inertial Brownian motion is ballistic then diffusive, and
# overdamped motion is diffusive.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * float(dt), until)


check_system(BrownianMotionSystem(n_particles=500, n_dim=2, random_state=0, solver=SDESolver(dt=0.005)))

# Check that inertial Brownian motion is ballistic below `m / gamma` and diffusive above, and overdamped is not.
system = BrownianMotionSystem(n_particles=4000, solver=SDESolver(dt=0.001), random_state=0).prepare()
trajectory = system.simulate(horizon=_horizon(1, 0.05))
positions = trajectory.get_values('beads.x')[..., 0]
np.testing.assert_allclose((positions[2] ** 2).mean(), 2 * (0.1 - 1 + np.exp(-0.1)), rtol=0.1)
overdamped = BrownianMotionSystem(
    n_particles=4000,
    inertial=False,
    solver=SDESolver(dt=0.01),
    random_state=0,
).prepare()
trajectory = overdamped.simulate(_horizon(10, 0.5))
np.testing.assert_allclose((trajectory.get_values('beads.x')[-1] ** 2).mean(), 2 * 10, rtol=0.1)
