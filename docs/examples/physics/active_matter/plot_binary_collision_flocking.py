"""
# Microscopic flocking with aligning binary collisions

The particles start at random headings. Every collision aligns the two partners, and the shared heading spreads until
most particles fly in one direction, so the points take one colour, which shows the heading.
"""

# %%
# The particles fly at unit speed on a torus of side 20 at the density 1, with self-diffusion events at unit rate,
# collisions at the distance 1/2, and the noise `sigma = 0.3`. The blueprint shows the whole torus and draws the
# particles larger than the system's visual does, so they read in the gallery thumbnail.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, cos, oo, sin
from sage.sets.real_set import RealSet
from scipy.optimize import brentq
from scipy.spatial import KDTree

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import UpdateLaw
from skcomplex.core.components.spaces import BaseSpace, ContinuousSpace
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Array, Observable, Period, Role, check_random_state


class FlockerView(AgentViewProtocol, Protocol):
    """Flocker as rules see it, with its heading.

    Args:
        agent:
            The Mesa agent.

        stepper:
            The stepper that runs the system.
    """

    x: float
    y: float
    theta: float


class FlockerElement(Element):
    """Self-propelled point particles at the points `x` and `y` of a periodic square, with the headings `theta`.

    The heading wraps around the circle.

    Args:
        label:
            The label of the agent or group.

        x:
            The initial first coordinate, one per particle or shared.

        y:
            The initial second coordinate, one per particle or shared.

        theta:
            The initial heading, one per particle or shared.

        n_members:
            The number of particles, or `None` for one.

        space:
            The continuous space of the particles, or `None` for none.
    """

    _visual = ('agents', {'color_by': 'theta', 'color_range': (0.0, 2 * math.pi)})

    def __init__(
        self,
        label: str,
        *,
        x: object = 0.0,
        y: object = 0.0,
        theta: Annotated[object, Period(2 * math.pi)] = 0.0,
        n_members: int | None = None,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members, space=space)
        self.x = x
        self.y = y
        self.theta = theta


class BinaryCollisionsInteraction(Interaction):
    """Motion, self-diffusion, and aligning collisions of self-propelled particles.

    The collisions are binary, and the particles move in steps of `1 / substeps`.

    In every substep of length `tau` each particle moves `speed * tau` along its heading, and with probability
    `1 - exp(-lam * tau)` its heading jumps by a Gaussian angle of standard deviation `sigma`. Two particles collide
    when their distance falls below `d0` during the substep, and both headings become the mean heading
    `arg(exp(i theta_1) + exp(i theta_2))` plus independent Gaussian angles of standard deviation `sigma`.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of particles.

        speed:
            The self-propulsion speed.

        lam:
            The rate of self-diffusion events.

        sigma:
            The standard deviation of the angular noise of both kinds of events.

        d0:
            The collision distance.

        substeps:
            The number of substeps per unit of time.
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        speed: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        lam: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        sigma: Annotated[float, RealSet.closed_open(0, oo)] = 0.3,
        d0: Annotated[float, RealSet.open(0, oo)] = 0.5,
        substeps: Annotated[float, RealSet.open(0, oo)] = 10.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.speed = speed
        self.lam = lam
        self.sigma = sigma
        self.d0 = d0
        self.substeps = substeps

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the rule of the whole system that moves the particles for one unit of time.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        self.laws_ = [UpdateLaw(context, self._fly)]

    def _fly(self, system: SystemView) -> None:
        """Move the particles for one unit of time.

        Every substep has self-diffusion and collisions.

        Args:
            system:
                The system.
        """
        agents = cast(list[FlockerView], system.get_agents(self.target))
        size = np.asarray(system.dimensions, dtype=float)
        positions = np.array([(agent.x, agent.y) for agent in agents], dtype=np.float64)
        headings = np.array([agent.theta for agent in agents], dtype=np.float64)
        speed, lam, sigma, d0 = (system.get_parameter(name) for name in ('speed', 'lam', 'sigma', 'd0'))
        substeps = max(1, round(system.get_parameter('substeps')))
        tau, rng = 1.0 / substeps, system.random_state
        touching = KDTree(positions, boxsize=size).query_pairs(d0)
        for _ in range(substeps):
            positions = np.mod(positions + speed * tau * np.column_stack([np.cos(headings), np.sin(headings)]), size)
            kicked = rng.random(len(headings)) < -math.expm1(-lam * tau)
            headings[kicked] += rng.normal(0.0, sigma, int(kicked.sum()))
            now = KDTree(positions, boxsize=size).query_pairs(d0)
            BinaryCollisionsInteraction._collide(headings, sorted(now - touching), sigma, rng)
            touching = now
        for agent, position, heading in zip(agents, positions, np.mod(headings, 2 * math.pi), strict=True):
            agent.x, agent.y = float(position[0]), float(position[1])
            agent.theta = float(heading)

    @staticmethod
    def _collide(headings: Array, pairs: list[tuple[int, int]], sigma: float, rng: np.random.Generator) -> None:
        """Set both headings of every pair to their mean plus independent Gaussian noise.

        The pairs come in random order.
        """
        for index in rng.permutation(len(pairs)):
            first, second = pairs[index]
            mean = math.atan2(
                math.sin(headings[first]) + math.sin(headings[second]),
                math.cos(headings[first]) + math.cos(headings[second]),
            )
            headings[first], headings[second] = mean + rng.normal(0.0, sigma, 2)


def _get_cosine(agent: FlockerView) -> float:
    """Return the first component of an agent's heading."""
    return cos(agent.theta)


def _get_sine(agent: FlockerView) -> float:
    """Return the second component of an agent's heading."""
    return sin(agent.theta)


def _get_polarization(s: SimpleNamespace) -> Expression:
    """Return the length of the mean heading, the polarization."""
    return (s.mean_cos**2 + s.mean_sin**2) ** 0.5


class BinaryCollisionFlockingSystem(BaseSystem):
    """Self-propelled particles that flock through aligning binary collisions.

    This is the Bertin-Droz-Grégoire system.

    Particles fly straight at a constant speed. Their headings jump by Gaussian angles in self-diffusion events at the
    rate `lam`, and two particles that come closer than `d0` both take their mean heading plus Gaussian noise. The
    hydrodynamic equations derived from the Boltzmann equation predict collective motion above the density `rho_t = pi
    lam (1 - exp(-sigma^2 / 2)) / (4 (exp(-sigma^2 / 2) - 2/3))`, for `speed = 1` and `d0 = 1/2`, so collective motion
    needs `sigma < sqrt(2 ln(3/2))`, about 0.90, at any density. The system has the agent group `birds` and the
    observables `mean_cos`, `mean_sin`, and `polarization`.

    Args:
        n_particles:
            The number of particles.

        size:
            The side of the periodic square.

        speed:
            The self-propulsion speed.

        lam:
            The rate of self-diffusion events.

        sigma:
            The standard deviation of the angular noise.

        d0:
            The collision distance.

        substeps:
            The number of substeps per unit of time.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the uniform initial positions and headings.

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
        - Bertin, Droz, and Grégoire 2006
        - Bertin, Droz, and Grégoire 2009
        - Bertin 2021
    """

    _topics = ('active matter', 'agents', 'flocking', 'collisions', 'boltzmann equation')

    def __init__(
        self,
        *,
        n_particles: int = 400,
        size: float = 20.0,
        speed: float = 1.0,
        lam: float = 1.0,
        sigma: float = 0.3,
        d0: float = 0.5,
        substeps: int = 10,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('mean_cos', _get_cosine, group='birds'),
            Observable('mean_sin', _get_sine, group='birds'),
            Observable('polarization', _get_polarization),
        ),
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
        self.speed = speed
        self.lam = lam
        self.sigma = sigma
        self.d0 = d0
        self.substeps = substeps

    def _build_system(self) -> System:
        """Return the system of self-propelled particles that flock through aligning binary collisions."""
        rng = check_random_state(self.random_state)
        headings = rng.uniform(0.0, 2 * math.pi, self.n_particles)
        positions = rng.uniform(0.0, self.size, (self.n_particles, 2))
        birds = FlockerElement(
            'birds',
            x=positions[:, 0],
            y=positions[:, 1],
            theta=headings,
            n_members=self.n_particles,
            space=ContinuousSpace(extent=(self.size, self.size), boundary='periodic'),
        )
        collisions = BinaryCollisionsInteraction(
            'collisions',
            target='birds',
            speed=self.speed,
            lam=self.lam,
            sigma=self.sigma,
            d0=self.d0,
            substeps=float(self.substeps),
        )
        return System(self.label, elements=[birds], interactions=[collisions])


SYSTEM = 'binary_collision_flocking'

torus = rrb.Spatial2DView(
    origin='/birds',
    name='birds',
    # Agents in a continuous space are drawn with y negated so that y points up, so the vertical range is mirrored.
    visual_bounds=rrb.VisualBounds2D(x_range=(0.0, 20.0), y_range=(-20.0, 0.0)),
    overrides={'birds': rr.Points2D.from_fields(radii=0.25).visualizer()},
)
blueprint = rrb.Blueprint(
    torus,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = BinaryCollisionFlockingSystem(sigma=0.3, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = system.prepare().simulate(horizon=np.arange(201), observers=[observer])

# %%
# The order-disorder transition in noise
# --------------------------------------
# The hydrodynamic equations derived from the Boltzmann equation predict collective motion above the density
# `rho_t(sigma) = pi lam (1 - exp(-sigma^2 / 2)) / (4 (exp(-sigma^2 / 2) - 2/3))`. At the density 1 this puts the
# threshold noise near 0.64. The stationary polarization of short runs should be large at low noise and drop to the
# finite-size level, near `1 / sqrt(N)`, at a noise close to the predicted threshold. The theory is an expansion near
# the threshold, so the simulated transition sits somewhat below it.


def threshold_density(sigma: float) -> float:
    """Return the density above which the hydrodynamic theory predicts collective motion, for `lam = 1`."""
    return math.pi * (1 - math.exp(-(sigma**2) / 2)) / (4 * (math.exp(-(sigma**2) / 2) - 2 / 3))


threshold = brentq(lambda sigma: threshold_density(sigma) - 1.0, 0.05, 0.89)
noises = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0])
polarizations = []
for sigma in noises:
    system_system = BinaryCollisionFlockingSystem(sigma=float(sigma), random_state=1)
    run = system_system.prepare().simulate(horizon=150)
    polarizations.append(np.mean(run.get_values('polarization')[75:]))
fig, (series, transition) = plt.subplots(1, 2, figsize=(10, 4))
series.plot(trajectory.times, trajectory.get_values('polarization'))
series.set_ylim(0, 1)
series.set_xlabel('time')
series.set_ylabel('polarization')
series.set_title('Ordering at sigma = 0.3')
transition.plot(noises, polarizations, 'o-', label='simulation')
transition.axvline(threshold, color='black', linestyle='--', label=f'predicted threshold {threshold:.2f}')
transition.axhline(1 / math.sqrt(400), color='grey', linestyle=':', label='1 / sqrt(N)')
transition.set_ylim(0, 1)
transition.set_xlabel('noise sigma')
transition.set_ylabel('stationary polarization')
transition.set_title('Polarization against the noise at density 1')
transition.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the particles flock at low noise and stay disordered above
# the largest threshold noise of about 0.90.


def _stationary_polarization(trajectory, start):
    """Return the polarization of a trajectory averaged over its frames from `start` on."""
    return float(np.mean(np.abs(np.asarray(trajectory.get_values('polarization'))[start:])))


check_system(BinaryCollisionFlockingSystem(sigma=0.3, random_state=0))
polarizations = []
for sigma in (0.2, 1.0):
    run = BinaryCollisionFlockingSystem(n_particles=400, size=20.0, sigma=sigma, random_state=0)
    polarizations.append(_stationary_polarization(run.prepare().simulate(horizon=np.arange(201.0)), 100))
ordered, disordered = polarizations
assert ordered > 0.6
assert disordered < 0.2
