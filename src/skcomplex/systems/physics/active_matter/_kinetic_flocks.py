"""Kinetic theory of flocking of Bertin, Droz, and Grégoire.

The theory runs over position and orientation.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression, cos, sin

from ....core.components.laws.utils import coordinate
from ....core.components.spaces import LatticeSpace, PhaseSpace
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, RungeKuttaSolver
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role
from ...general.kinetics import EncounterInteraction
from ..common.fields import AdvectionInteraction, PhaseSpaceDensityElement

ANTIPODAL = 1e-9
BERTIN_DROZ_GREGOIRE_SOLVER = RungeKuttaSolver(dt=0.05)


class AngularAlignmentInteraction(EncounterInteraction):
    """Binary collisions of self-propelled particles.

    Pairs of particles leave a collision at their mean angle plus a wrapped normal noise.

    A pair of angles meets at the rate `4 d0 v0 |sin((a - b) / 2)|`, the frequency of Bertin, Droz, and Grégoire, with
    `d0` the interaction range and `v0` the speed. A pair of opposite angles leaves at either of its two mean angles
    with equal probability.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        candidate:
            The path of the field on a phase space with a periodic orientation axis.

        field:
            The path of the field the candidate meets, usually the candidate itself.

        angles:
            The number of cells of the orientation axis on `[0, 2 pi)`.

        frequency:
            The product `d0 v0` of the interaction range and the speed.

        noise:
            The standard deviation of the noise of the outcome.

        state:
            The name of the state of the density.

    Examples:
        >>> from skcomplex.systems.physics.active_matter import AngularAlignmentInteraction
        >>> align = AngularAlignmentInteraction('align', candidate='flock', field='flock', frequency=0.5, noise=0.5)
        >>> align.outcome
        'conservative'
    """

    def __init__(
        self,
        label: str,
        *,
        candidate: Role,
        field: Role,
        angles: int = 32,
        frequency: float = 1.0,
        noise: float = 0.5,
        state: str = 'x',
    ) -> None:
        super().__init__(
            label,
            candidate=candidate,
            field=field,
            rate=self._get_rate,
            kernel=self._get_kernel,
            state=state,
        )
        self.angles = angles
        self.frequency = frequency
        self.noise = noise

    def _get_centres(self) -> npt.NDArray[np.float64]:
        """Return the angle of every cell."""
        return 2 * np.pi * (np.arange(self.angles) + 0.5) / self.angles

    def _get_rate(self, _: SimpleNamespace) -> npt.NDArray[np.float64]:
        """Return the rate of every pair of angles times the cell width of the partner."""
        centres = self._get_centres()
        return 8 * np.pi / self.angles * self.frequency * np.abs(np.sin(np.subtract.outer(centres, centres) / 2))

    def _get_noise_weights(
        self,
        centres: npt.NDArray[np.float64],
        means: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Return the wrapped normal weight of every angle around each pair's mean angle."""
        gaps = np.angle(np.exp(1j * (centres[None, None, :] - means[:, :, None])))
        return np.exp(-(gaps**2) / (2 * self.noise**2))

    def _get_kernel(self, _: SimpleNamespace) -> npt.NDArray[np.float64]:
        """Return the probability of every outcome angle of every pair of angles.

        The outcome angles spread around the mean angle of the pair.
        """
        centres = self._get_centres()
        cosines, sines = np.cos(centres), np.sin(centres)
        along, across = np.add.outer(cosines, cosines), np.add.outer(sines, sines)
        means = np.arctan2(across, along)
        opposite = np.hypot(along, across) < ANTIPODAL
        means = np.where(opposite, centres[:, None] + np.pi / 2, means)
        weights = self._get_noise_weights(centres, means)
        weights = np.where(
            opposite[:, :, None],
            (weights + self._get_noise_weights(centres, means + np.pi)) / 2,
            weights,
        )
        return weights / weights.sum(axis=2, keepdims=True)


class AngularDiffusionInteraction(EncounterInteraction):
    """Self-diffusion of self-propelled particles, a linear redistribution.

    The particles change their angle at a rate by a wrapped normal noise.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        candidate:
            The path of the field on a phase space with a periodic orientation axis.

        angles:
            The number of cells of the orientation axis on `[0, 2 pi)`.

        tumbling:
            The rate of the events.

        noise:
            The standard deviation of the noise of an event.

        state:
            The name of the state of the density.

    Examples:
        >>> from skcomplex.systems.physics.active_matter import AngularDiffusionInteraction
        >>> AngularDiffusionInteraction('tumble', candidate='flock', angles=8, tumbling=1.0, noise=0.5).field
    """

    def __init__(
        self,
        label: str,
        *,
        candidate: Role,
        angles: int = 32,
        tumbling: float = 1.0,
        noise: float = 0.5,
        state: str = 'x',
    ) -> None:
        super().__init__(label, candidate=candidate, rate=self._get_rate, kernel=self._get_kernel, state=state)
        self.angles = angles
        self.tumbling = tumbling
        self.noise = noise

    def _get_rate(self, _: SimpleNamespace) -> float:
        """Return the rate of the events."""
        return self.tumbling

    def _get_kernel(self, _: SimpleNamespace) -> npt.NDArray[np.float64]:
        """Return the probability of every angle after an event at every angle."""
        centres = 2 * np.pi * (np.arange(self.angles) + 0.5) / self.angles
        gaps = np.angle(np.exp(1j * np.subtract.outer(centres, centres)))
        weights = np.exp(-(gaps**2) / (2 * self.noise**2))
        return weights / weights.sum(axis=1, keepdims=True)


class BertinDrozGregoireSystem(BaseSystem):
    """The kinetic theory of flocking.

    Its polar order grows above a transition density.

    Particles stream along their orientation, tumble at a rate by a wrapped normal noise, and align in binary collisions
    at their mean angle with the same noise. A homogeneous disordered state is unstable above the density `pi tumbling
    (1 - exp(-noise^2 / 2)) / (8 interaction_range speed (exp(-noise^2 / 2) - 2 / 3))`. The system has the density
    `flock.x`.

    `simulate()` runs to time 0.5 in frames 0.1 apart by default.

    Args:
        positions:
            The number of positions along each of the two periodic position axes of unit spacing.

        angles:
            The number of cells of the orientation axis.

        density:
            The density of the homogeneous state.

        speed:
            The speed of the particles.

        interaction_range:
            The interaction range.

        tumbling:
            The rate of the tumbling events.

        noise:
            The standard deviation of the noise of tumbling and alignment.

        perturbation:
            The relative amplitude of the initial polar perturbation.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables compiled with the problem, or none for the tuned ones.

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
            The solver of the problem: `'auto'` for Runge-Kutta steps of 0.05, the name of a solver, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Bertin, Droz, and Grégoire 2006
        - Bertin, Droz, and Grégoire 2009

    Examples:
        >>> from skcomplex.systems.physics.active_matter import BertinDrozGregoireSystem
        >>> BertinDrozGregoireSystem(positions=2, angles=8).prepare().simulate(horizon=0).get_values('flock.x').shape[1]
        32
    """

    _horizon = np.arange(6) * 0.1

    _topics = ('field', 'kinetic', 'phase space', 'flocking', 'pde')

    def __init__(
        self,
        *,
        positions: int = 4,
        angles: int = 16,
        density: float = 1.0,
        speed: float = 1.0,
        interaction_range: float = 0.5,
        tumbling: float = 1.0,
        noise: float = 0.5,
        perturbation: float = 0.01,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = BERTIN_DROZ_GREGOIRE_SOLVER,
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
        self.positions = positions
        self.angles = angles
        self.density = density
        self.speed = speed
        self.interaction_range = interaction_range
        self.tumbling = tumbling
        self.noise = noise
        self.perturbation = perturbation

    def _build_system(self) -> System:
        """Return the system of a homogeneous flock with a small polar perturbation."""
        axis = ('theta', self.angles, 0.0, 2 * math.pi, True)
        position = LatticeSpace((self.positions, self.positions), discretization='finite-volume')
        space = PhaseSpace(position, [axis]).prepare()
        theta = space.coordinates_['theta']
        profile = self.density * (1.0 + self.perturbation * np.cos(theta)) / (2 * math.pi)
        flock = PhaseSpaceDensityElement('flock', x=np.broadcast_to(profile, space.shape_).ravel(), space=space)

        def drift(_: SimpleNamespace) -> list[Expression]:
            return [self.speed * cos(coordinate('theta')), self.speed * sin(coordinate('theta')), 0]

        return System(
            self.label,
            elements=[flock],
            interactions=[
                AdvectionInteraction('stream', target='flock', state='x', drift=drift),
                AngularDiffusionInteraction(
                    'tumble',
                    candidate='flock',
                    angles=self.angles,
                    tumbling=self.tumbling,
                    noise=self.noise,
                ),
                AngularAlignmentInteraction(
                    'align',
                    candidate='flock',
                    field='flock',
                    angles=self.angles,
                    frequency=self.interaction_range * self.speed,
                    noise=self.noise,
                ),
            ],
        )
