"""The active Brownian particles that several active matter scripts share."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence

import numpy as np

from shared.physics.particles import (
    ActiveDiffusionInteraction,
    ActiveParticleElement,
    SelfPropulsionInteraction,
)
from skcomplex.core.components.spaces import ContinuousSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SDESolver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, check_random_state

SDE_SOLVER = SDESolver(dt=0.01)


class ActiveBrownianParticlesSystem(BaseSystem):
    """Active Brownian particles in the plane.

    The particles swim at a constant speed in a diffusing direction.

    Their mean squared displacement is ballistic below the persistence time `1 / D_r` and diffusive above it, with the
    effective diffusion coefficient `D_t + v^2 / (2 D_r)`. The system has the positions `swimmers.x` and orientations
    `swimmers.theta`.

    Args:
        n_particles:
            The number of particles.

        speed:
            The self-propulsion speed.

        D_t:
            The translational diffusion coefficient.

        D_r:
            The rotational diffusion coefficient.

        size:
            The side of the square in which the particles start.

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
        - Bechinger et al. 2016
        - Volpe, Gigan, and Volpe 2014
    """

    _topics = ('active matter', 'sde', 'self-propulsion', 'diffusion')

    @staticmethod
    def _get_swimmers(
        n_particles: int,
        size: float,
        random_state: int | np.random.Generator | None,
    ) -> tuple[Array, Array]:
        """Return uniform positions in a square and uniform orientations."""
        rng = check_random_state(random_state)
        return rng.uniform(0.0, size, (n_particles, 2)), rng.uniform(0.0, 2 * math.pi, n_particles)

    def __init__(
        self,
        *,
        n_particles: int = 200,
        speed: float = 3.0,
        D_t: float = 0.1,
        D_r: float = 1.0,
        size: float = 50.0,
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
        self.speed = speed
        self.D_t = D_t
        self.D_r = D_r
        self.size = size

    def _build_system(self) -> System:
        """Return the system of active Brownian particles in the plane."""
        positions, angles = ActiveBrownianParticlesSystem._get_swimmers(self.n_particles, self.size, self.random_state)
        swimmers = ActiveParticleElement(
            'swimmers',
            x=positions,
            theta=angles,
            n_members=self.n_particles,
            space=ContinuousSpace(n_dim=2),
        )
        return System(
            self.label,
            elements=[swimmers],
            interactions=[
                ActiveDiffusionInteraction('diffusion', target='swimmers', D_t=self.D_t, D_r=self.D_r),
                SelfPropulsionInteraction('propulsion', target='swimmers', speed=self.speed),
            ],
        )
