"""
# Ginelli nematic particles

Self-propelled particles that align with the axes of their neighbours, not their directions, come to share one axis but
move both ways along it: the points split into two colors, the two opposite headings along the common axis.
"""

# %%
# Four hundred particles move `v0 = 0.3` per step in a periodic box of side 10 with noise `eta = 0.08`. The blueprint
# shows the whole box and draws the particles larger than the system's visual does, so they read in the gallery
# thumbnail.

import math
from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from shared.checks import check_system
from shared.physics.flocks import (
    HEADINGS,
    GregoireChateSystem,
    HeadingAlignmentInteraction,
    get_orders,
)
from shared.physics.particles import PropulsionStepInteraction
from skcomplex.core.components.elements import Element
from skcomplex.core.components.spaces import BaseSpace, ContinuousSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Period


class NematicParticleElement(Element):
    """Polar particles with the positions `x` and the headings `theta`.

    `HeadingAlignmentInteraction` with `nematic=True` sets the new heading to the circular mean of the headings within
    the unit distance, itself included, each flipped to the side nearer the particle's own heading, plus a uniform
    angle in `[-eta pi, eta pi]` with the noise `eta` of the interaction. A propulsion step moves the particle along
    its heading.

    Args:
        label:
            The label of the particles.

        x:
            The initial positions, one row per particle or shared.

        theta:
            The initial headings, one per particle or shared.

        n_members:
            The number of particles, or `None` for one.

        space:
            The continuous space of the particles, or `None` for none.
    """

    _visual = HEADINGS

    def __init__(
        self,
        label: str,
        *,
        x: object = (0.0, 0.0),
        theta: Annotated[object, Period(2 * math.pi)] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.x = x
        self.theta = theta


class GinelliNematicsSystem(BaseSystem):
    """Polar particles with nematic alignment.

    The particles order along a common axis but move both ways along it.

    At every step particle `i` takes the direction of `sum_j sign(cos(theta_j - theta_i)) exp(i theta_j)` over the
    particles within the unit distance, itself included, so it aligns with the axis of every neighbour on the side
    nearer its own heading, plus a uniform angle in `[-eta pi, eta pi]`, and moves `v0` along it. At low noise the
    particles share an axis, with as many moving one way as the other: the nematic order parameter `|<exp(2 i theta)>|`
    grows towards 1 while the polar order parameter stays small. The system has the positions `flock.x`, the headings
    `flock.theta`, and the observables `polarization` and `nematic_order`.

    Args:
        n_particles:
            The number of particles.

        size:
            The side of the periodic box, in units of the interaction radius.

        v0:
            The distance a particle moves in one step.

        eta:
            The amplitude of the noise, as a fraction of `pi`.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the uniform initial positions and headings.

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
        - Ginelli et al. 2010
        - Chaté 2020
    """

    _topics = ('active matter', 'flocking', 'nematic', 'discrete time', 'neighborhood')

    def __init__(
        self,
        *,
        n_particles: int = 400,
        size: float = 10.0,
        v0: float = 0.3,
        eta: float = 0.08,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = tuple(get_orders('flock')),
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
        self.n_particles = n_particles
        self.size = size
        self.v0 = v0
        self.eta = eta

    def _build_system(self) -> System:
        """Return the system of polar particles with nematic alignment."""
        x, theta = GregoireChateSystem._get_flockers(self.n_particles, self.size, self.random_state)
        flock = NematicParticleElement(
            'flock',
            x=x,
            theta=theta,
            n_members=self.n_particles,
            space=ContinuousSpace(extent=(self.size, self.size), boundary='periodic'),
        )
        return System(
            self.label,
            elements=[flock],
            interactions=[
                PropulsionStepInteraction('propulsion', target='flock', speed=self.v0),
                HeadingAlignmentInteraction('alignment', target='flock', nematic=True, eta=self.eta),
            ],
        )


SYSTEM = 'ginelli_nematics'

box = rrb.Spatial2DView(
    origin='/flock',
    name='flock',
    # Points are drawn with y negated so that y points up, so the vertical range is mirrored.
    visual_bounds=rrb.VisualBounds2D(x_range=(0.0, 10.0), y_range=(-10.0, 0.0)),
    overrides={'flock': rr.Points2D.from_fields(radii=0.15).visualizer()},
)
blueprint = rrb.Blueprint(
    box,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = GinelliNematicsSystem(n_particles=400, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
simulation = system.prepare().simulate(observers=[observer], horizon=150)

# %%
# Nematic and polar order
# -----------------------
# Nematic alignment orders the axes, so the nematic order parameter `|<exp(2 i theta)>|` should approach one while the
# polar order parameter `|<exp(i theta)>|` stays near the finite-size level `1 / sqrt(N)`, since as many particles move
# one way as the other. Both should fall as the noise grows.

noises = np.linspace(0.04, 0.4, 10)
nematic, polar = [], []
for noise in noises:
    system_system = GinelliNematicsSystem(n_particles=400, eta=noise, random_state=1)
    trajectory = system_system.prepare().simulate(horizon=np.arange(31) * 5.0)
    nematic.append(np.mean(np.asarray(trajectory.get_values('nematic_order'), dtype=float)[-10:]))
    polar.append(np.mean(np.asarray(trajectory.get_values('polarization'), dtype=float)[-10:]))
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(noises, nematic, 'o-', label='nematic order')
ax.plot(noises, polar, 's-', label='polar order')
ax.axhline(1 / np.sqrt(400), color='grey', linestyle=':', label='1 / sqrt(N)')
ax.set_ylim(0, 1)
ax.set_xlabel('noise eta')
ax.set_ylabel('stationary order')
ax.set_title('Nematic order without polar order')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and nematic alignment orders the axes of the particles while
# they keep moving both ways along it.

check_system(GinelliNematicsSystem(n_particles=400, random_state=0))
run = GinelliNematicsSystem(random_state=0).prepare().simulate(np.arange(0.0, 201.0, 10.0))
assert np.asarray(run.get_values('nematic_order'))[-1] > 0.85
assert np.asarray(run.get_values('polarization'))[-1] < 0.8
