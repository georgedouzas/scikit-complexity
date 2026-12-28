"""The soft repulsive swimmers that the active matter scripts of motility-induced phase separation share."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import numpy as np
from sage.all__sagemath_symbolics import SR, oo, sqrt
from sage.sets.real_set import RealSet

from shared.physics.particles import ActiveDiffusionInteraction, ActiveParticleElement, SelfPropulsionInteraction
from skcomplex.components.interactions import BaseInteraction
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.utils import neighbors
from skcomplex.components.spaces import ContinuousSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver, SDESolver
from skcomplex.systems import BaseSystem, Interaction, System
from skcomplex.types import Array, Observable, Role, check_random_state

MOTILITY_INDUCED_PHASE_SEPARATION_SOLVER = SDESolver(dt=0.005)


class SoftSphereInteraction(Interaction):
    """Soft repulsion between overlapping spheres.

    The energy is `k (cutoff - r)^2 / 2` closer than the cutoff, so every member is pushed by `k (cutoff - r)` along the
    line of centres from each member that overlaps it, `x_i' += sum_j k (cutoff - r_ij) (x_i - x_j) / r_ij`. In a
    periodic box the separations are minimum images. The push moves an overdamped sphere, and with `inertia` it moves
    the acceleration instead, `DynamicLaw(target=x.diff(t, 2), rate=push / m)`, divided by the mass `m` of a sphere that
    has one. It is the contact of disks in a granular layer, of cells in a tissue, or of swimmers that bump into each
    other.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of spheres.

        cutoff:
            The contact distance, the sum of the two radii.

        k:
            The stiffness.

        inertia:
            Whether the push moves the acceleration of a sphere, divided by its mass `m` when it has one.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        cutoff: Annotated[float, RealSet.open(0, oo)] = 1.0,
        k: Annotated[float, RealSet.open(0, oo)] = 100.0,
        inertia: bool = False,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.cutoff = cutoff
        self.k = k
        self.inertia = inertia

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the push of the overlapping neighbours on every sphere.

        Args:
            context:
                The namespace of the target, the time `t`, and the constants.
        """
        super()._prepare(context)
        s, x = context, context.get_value(f'{self.target}.x')
        separation = x - s.get_value(f'{self.target}.other').x
        r = sqrt(separation.dot_product(separation))
        distance = SR.var('r', domain='positive')
        slope = (s.get_value('k') * (s.get_value('cutoff') - distance) ** 2 / 2).diff(distance).subs({distance: r})
        push = neighbors(-slope * separation / r, neighborhood=Neighborhood('radius', {'radius': self.cutoff}))
        if self.inertia:
            mass = getattr(s.get_value(self.target), 'm', None)
            self.laws_ = [DynamicLaw(target=x.diff(s.get_value('time'), 2), rate=push if mass is None else push / mass)]
        else:
            self.laws_ = [DynamicLaw(target=x.diff(s.get_value('time')), rate=push)]


class MotilityInducedPhaseSeparationSystem(BaseSystem):
    """Repulsive active Brownian disks of unit diameter.

    The disks phase separate into clusters at high speed.

    Disks that collide head on block each other until their orientations diffuse away, so fast swimmers with slow
    rotational diffusion, a large Péclet number `v / D_r`, accumulate where they are slow and form dense clusters in a
    dilute gas. The system has the positions `swimmers.x` and orientations `swimmers.theta`.

    Args:
        n_particles:
            The number of disks.

        packing_fraction:
            The fraction of the periodic box the disks cover.

        speed:
            The self-propulsion speed.

        D_r:
            The rotational diffusion coefficient.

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
        - Cates and Tailleur 2015
        - Bechinger et al. 2016
        - Fily and Marchetti 2012
    """

    _topics = ('active matter', 'sde', 'phase separation', 'pair interaction')

    @staticmethod
    def _get_disks(
        n_particles: int,
        size: float,
        random_state: int | np.random.Generator | None,
    ) -> tuple[Array, Array]:
        """Return positions on a jittered square grid over a box, and uniform orientations."""
        rng = check_random_state(random_state)
        side = math.ceil(math.sqrt(n_particles))
        spacing = size / side
        grid = np.stack(np.meshgrid(np.arange(side), np.arange(side)), axis=-1).reshape(-1, 2)[:n_particles]
        positions = np.mod((grid + 0.5) * spacing + rng.normal(0.0, 0.05 * spacing, (n_particles, 2)), size)
        return positions, rng.uniform(0.0, 2 * math.pi, n_particles)

    @staticmethod
    def _get_active_disks(
        n_particles: int,
        size: float,
        speed: float,
        D_r: float,
        random_state: int | np.random.Generator | None,
    ) -> tuple[ActiveParticleElement, list[BaseInteraction]]:
        """Return active Brownian disks in a periodic box, and their diffusion and propulsion."""
        positions, angles = MotilityInducedPhaseSeparationSystem._get_disks(n_particles, size, random_state)
        swimmers = ActiveParticleElement(
            'swimmers',
            x=positions,
            theta=angles,
            n_members=n_particles,
            space=ContinuousSpace(extent=(size, size), boundary='periodic'),
        )
        interactions: list[BaseInteraction] = [
            ActiveDiffusionInteraction('diffusion', target='swimmers', D_t=0.0, D_r=D_r),
            SelfPropulsionInteraction('propulsion', target='swimmers', speed=speed),
        ]
        return swimmers, interactions

    def __init__(
        self,
        *,
        n_particles: int = 400,
        packing_fraction: float = 0.5,
        speed: float = 1.0,
        D_r: float = 0.01,
        k: float = 50.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = MOTILITY_INDUCED_PHASE_SEPARATION_SOLVER,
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
        self.packing_fraction = packing_fraction
        self.speed = speed
        self.D_r = D_r
        self.k = k

    def _build_system(self) -> System:
        """Return the system of repulsive active Brownian disks of unit diameter."""
        size = math.sqrt(self.n_particles * math.pi / 4 / self.packing_fraction)
        swimmers, interactions = MotilityInducedPhaseSeparationSystem._get_active_disks(
            self.n_particles,
            size,
            self.speed,
            self.D_r,
            self.random_state,
        )
        repulsion = SoftSphereInteraction('contact', target='swimmers', cutoff=1.0, k=self.k)
        return System(
            self.label,
            components=[swimmers, *interactions, repulsion],
        )
