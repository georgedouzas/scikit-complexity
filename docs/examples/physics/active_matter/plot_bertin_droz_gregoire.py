"""
# Bertin-Droz-Grégoire kinetic flocking

Bertin, Droz, and Grégoire turned the Vicsek rules into a kinetic equation for the density of particles over position
and orientation. Particles tumble at a fixed rate by a noisy angle, which loses polar order, and collide in pairs and
leave at their mean angle with the same noise, which gains it. Above a transition density the gain wins, so a nearly
isotropic gas orders spontaneously. The chart shows the polar order of a homogeneous gas at twice the transition
density, which grows exponentially and saturates.
"""

# %%
# The example builds `BertinDrozGregoireSystem` on a single position with 32 orientations, since the initial state of
# the system is homogeneous and streaming therefore leaves it so. With the noise 0.5, the interaction range 0.5, and the
# unit speed and tumbling rate of the defaults, the transition density is close to 0.43. The observable `polar_order` is
# computed from the density at every frame of 1 up to `t = 60`, and the default blueprint shows the observables first.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import Expression, cos, sin

from shared.checks import check_system
from shared.general.kinetics import EncounterInteraction
from shared.physics.fields import AdvectionInteraction, PhaseSpaceDensityElement
from skcomplex.core.components.laws.utils import coordinate
from skcomplex.core.components.spaces import LatticeSpace, PhaseSpace
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role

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
    """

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


SYSTEM = 'bertin_droz_gregoire'
ANGLES = 32
NOISE = 0.5
SURVIVAL = np.exp(-(NOISE**2) / 2)
TRANSITION = np.pi * (1 - SURVIVAL) / (8 * 0.5 * (SURVIVAL - 2 / 3))
THETA = 2 * np.pi * (np.arange(ANGLES) + 0.5) / ANGLES


def polar_order(_, values):
    """Return the modulus of the mean of the unit vectors of the orientations."""
    density = np.ravel(values['flock.x'])
    return np.abs(density @ np.exp(1j * THETA)) / density.sum()


observables = [Observable('polar_order', function=polar_order)]
system = BertinDrozGregoireSystem(positions=1, angles=ANGLES, density=2 * TRANSITION)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', primary='observables', interval=1)
solver = RungeKuttaSolver(dt=0.2)
trajectory = (
    system.set_params(solver=solver, observables=observables)
    .prepare()
    .simulate(observers=[observer], horizon=np.arange(61.0))
)

# %%
# The transition to polar order
# -----------------------------
# Linearizing the equation about the isotropic gas gives the growth rate
# `8 interaction_range speed (exp(-noise^2 / 2) - 2 / 3) (density - transition) / pi` of a small polar order, which is
# negative below the transition density and positive above it. The rate measured over the first 10 units of time should
# follow this line. Started from a larger polar order, so that the slow growth near the transition does not hide it, the
# polar order at long times should rise steeply from zero above the transition, where the chart starts it, and level off
# at larger densities. Only the start values change between the runs, so the prepared system takes each homogeneous
# start as its history and simulates again without compiling again.


def run_gas(ratio, perturbation, end):
    """Return the polar order at the start and the end of a run from a homogeneous gas with a polar perturbation."""
    start = ratio * TRANSITION * (1 + perturbation * np.cos(THETA)) / (2 * np.pi)
    run = system.prepare({'flock.x': start}).simulate(horizon=np.arange(2) * end)
    return run.get_values('polar_order')


ratios = np.array([0.5, 0.8, 1.2, 1.5, 2.0, 3.0, 4.0])
rates = []
for ratio in ratios:
    order = run_gas(ratio, 0.01, 10.0)
    rates.append(np.log(order[-1] / order[0]) / 10)
above = ratios[ratios > 1]
orders = [run_gas(ratio, 0.5, 150.0)[-1] for ratio in above]
grid = np.linspace(ratios[0], ratios[-1], 100)
theory = 8 * 0.5 * (SURVIVAL - 2 / 3) * (grid - 1) * TRANSITION / np.pi

fig, (growth, saturation) = plt.subplots(1, 2, figsize=(10, 4))
growth.plot(ratios, rates, 'o', label='simulation')
growth.plot(grid, theory, 'k--', label='linear theory')
growth.axhline(0, color='gray', linewidth=0.8)
growth.axvline(1, color='gray', linewidth=0.8)
growth.set_xlabel('density / transition density')
growth.set_ylabel('growth rate of the polar order')
growth.set_title('The isotropic gas turns unstable at the transition')
growth.legend()
saturation.plot([1.0, *above], [0.0, *orders], 'o-')
saturation.axvline(1, color='gray', linewidth=0.8)
saturation.set_xlabel('density / transition density')
saturation.set_ylabel('polar order at t = 150')
saturation.set_title('Polar order rises from zero above it')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the polarization of a homogeneous flock decays 20 percent
# below the transition density and grows 20 percent above it.


def _polarization_change(factor):
    """Return the ratio of the final and initial polarization moments of a homogeneous flock."""
    flock = BertinDrozGregoireSystem(
        positions=1,
        angles=ANGLES,
        density=factor * TRANSITION,
        interaction_range=0.5,
        noise=0.5,
    )
    values = np.asarray(flock.prepare().simulate(horizon=np.array([0.0, 2.0])).get_values('flock.x'))
    return float((values[-1] @ np.cos(THETA)) / (values[0] @ np.cos(THETA)))


check_system(BertinDrozGregoireSystem(positions=1, angles=ANGLES, density=2 * TRANSITION).set_params(solver=solver))
for factor, grows in [(0.8, False), (1.2, True)]:
    assert (_polarization_change(factor) > 1.0) is grows, factor
