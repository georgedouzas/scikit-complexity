"""
# Living crystals

Light-activated colloids swim and attract each other through the chemical gradients they create, as in the
experiments of Palacci and coworkers. Swimmers that meet stick together, and the clusters merge into crystallites
with hexagonal order that drift and turn as the swimming of their members pulls them around. The view shows 100
colloids of radius 1 in a periodic square of side 50, gathered into a few hexagonal crystallites.
"""

# %%
# The example builds `LivingCrystalsSystem` with swimming speed 3, rotational diffusion 1, and phoretic attraction
# of strength 20 within a range of 10. The catalog registers the Euler-Maruyama stepper with steps of 0.002 for the
# stiff repulsion between colloids, so it is passed explicitly. The observer saves every frame of 0.2 with the default
# blueprint, whose primary view shows the colloids.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo, sqrt
from sage.sets.real_set import RealSet
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from shared.checks import check_system
from shared.physics.collective import (
    MotilityInducedPhaseSeparationSystem,
    SoftSphereInteraction,
)
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import DynamicLaw, RateLaw
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Observable, Role

LIVING_CRYSTALS_SOLVER = SDESolver(dt=0.002)


class PhoreticAttractionInteraction(Interaction):
    """Phoretic attraction between active colloids, the pair potential `-v0 R^2 / r`.

    Every member of a pair closer than the cutoff drifts towards the other at the speed `v0 R^2 / r^2`. It is a
    light-activated colloid that gathers others by the chemicals it releases.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the colloids, with the positions `x`.

        v0:
            The drift speed at the distance `R`.

        R:
            The particle radius.

        cutoff:
            The distance beyond which the attraction is neglected.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        v0: Annotated[float, RealSet.closed_open(0, oo)] = 20.0,
        R: Annotated[float, RealSet.open(0, oo)] = 1.0,
        cutoff: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.v0 = v0
        self.R = R
        self.cutoff = cutoff

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the drift of every colloid of the target towards its neighbours within the cutoff.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s = context
        x = s.target.x
        separation = x - s.target.other.x
        r = sqrt(separation.dot_product(separation))
        drift = -s.v0 * s.R**2 / r**2 * separation / r
        self.laws_ = [
            DynamicLaw(target=x, rate=neighbors(drift, neighborhood=Neighborhood('radius', {'radius': self.cutoff}))),
        ]


class LivingCrystalsSystem(BaseSystem):
    """Active colloids of radius 1 with phoretic attraction.

    The colloids gather into clusters that slowly coarsen.

    The colloids swim as active Brownian particles, drift towards each other at the speed `v0 / r^2` within the cutoff,
    and a stiff soft repulsion stands in for the hard-sphere correction at contact. The system has the positions
    `swimmers.x` and orientations `swimmers.theta`.

    Args:
        n_particles:
            The number of colloids.

        size:
            The side of the periodic box.

        speed:
            The self-propulsion speed.

        D_r:
            The rotational diffusion coefficient.

        v0:
            The phoretic drift speed at the distance of one radius.

        cutoff:
            The distance beyond which the attraction is neglected.

        k:
            The stiffness of the repulsion times the mobility.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial positions and orientations.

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
        - Palacci et al. 2013
    """

    _topics = ('active matter', 'sde', 'clusters', 'phoresis', 'pair interaction')

    def __init__(
        self,
        *,
        n_particles: int = 100,
        size: float = 50.0,
        speed: float = 3.0,
        D_r: float = 1.0,
        v0: float = 20.0,
        cutoff: float = 10.0,
        k: float = 200.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = LIVING_CRYSTALS_SOLVER,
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
        self.speed = speed
        self.D_r = D_r
        self.v0 = v0
        self.cutoff = cutoff
        self.k = k

    def _build_system(self) -> System:
        """Return the system of active colloids with phoretic attraction."""
        swimmers, interactions = MotilityInducedPhaseSeparationSystem._get_active_disks(
            self.n_particles,
            self.size,
            self.speed,
            self.D_r,
            self.random_state,
        )
        repulsion = SoftSphereInteraction('contact', target='swimmers', cutoff=2.0, k=self.k)
        attraction = PhoreticAttractionInteraction(
            'phoresis',
            target='swimmers',
            v0=self.v0,
            R=1.0,
            cutoff=self.cutoff,
        )
        return System(
            self.label,
            elements=[swimmers],
            interactions=[*interactions, repulsion, attraction],
        )


SYSTEM = 'living_crystals'

system = LivingCrystalsSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
solver = SDESolver(dt=0.002)
trajectory = system.set_params(solver=solver).prepare().simulate(observers=[observer], horizon=np.arange(201) * 0.2)

# %%
# Clustering by phoretic attraction
# ---------------------------------
# Two colloids belong to one cluster when their centres are closer than 2.5, a little more than a diameter. Without
# attraction the swimmers only meet in brief collisions, so the share of colloids in clusters of three or more should
# stay low and fluctuate. With the attraction it should rise within a few units of time to nearly all colloids and
# stay there, as the crystallites hold together at this strength.


def clustered_share(positions, side=50.0):
    """Return the share of colloids in clusters of at least three at each frame."""
    shares = []
    for frame in positions:
        tree = cKDTree(np.mod(frame, side), boxsize=side)
        _, labels = connected_components(tree.sparse_distance_matrix(tree, 2.5), directed=False)
        sizes = np.bincount(labels)
        shares.append((sizes[labels] >= 3).mean())
    return np.array(shares)


fig, ax = plt.subplots(figsize=(7, 4))
times = trajectory.times
ax.plot(times, clustered_share(trajectory.get_values('swimmers.x')), label='with attraction, v0 = 20')
passive_system = LivingCrystalsSystem(v0=0.0, random_state=0, solver=solver)
passive = passive_system.prepare().simulate(horizon=np.arange(201) * 0.2)
ax.plot(times, clustered_share(passive.get_values('swimmers.x')), label='without attraction, v0 = 0')
ax.set_xlabel('time t')
ax.set_ylabel('share of colloids in clusters of 3 or more')
ax.set_title('Phoretic attraction gathers the swimmers into living clusters')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and active colloids gather into clusters with phoretic
# attraction and stay apart without it.


def _horizon(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last one `until` itself."""
    return np.minimum(np.arange(math.ceil(until / dt - 1e-9) + 1) * dt, until)


def _mean_neighbors(positions, size, radius):
    """Return the mean number of neighbours closer than a radius in a periodic box."""
    separations = positions[:, None] - positions[None]
    separations -= size * np.rint(separations / size)
    distances = np.linalg.norm(separations, axis=-1)
    np.fill_diagonal(distances, np.inf)
    return (distances < radius).sum(axis=1).mean()


check_system(LivingCrystalsSystem(random_state=0).set_params(solver=solver))
counts = {}
for v0 in (0.0, 50.0):
    colloids = LivingCrystalsSystem(n_particles=50, size=30.0, v0=v0, solver=SDESolver(dt=0.002), random_state=0)
    run = colloids.prepare().simulate(horizon=_horizon(5, 0.5))
    counts[v0] = _mean_neighbors(run.get_values('swimmers.x')[-1], 30.0, 2.5)
assert counts[50.0] > 4 * counts[0.0]
