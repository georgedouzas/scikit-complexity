"""
# Active Brownian particles with local alignment

The swimmers start at random headings. The alignment torque between neighbours spreads one heading through the box, so
the swimmers end up moving together, and the points take one colour, which shows the heading.
"""

# %%
# The swimmers move in a periodic box of side 20 at the density 0.5, and the alignment strength is eight times its
# threshold. The blueprint shows the whole box and draws the swimmers larger than the system's visual does, so they
# read in the gallery thumbnail.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import Expression, I, exp, oo, sin
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.particles import ActiveDiffusionInteraction, ActiveParticleElement, SelfPropulsionInteraction
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.components.laws.utils import neighbors
from skcomplex.core.components.spaces import ContinuousSpace, Neighborhood
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SDESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state

HEADINGS = (
    'points',
    {'position': 'x', 'radius': 0.3, 'color_by': 'theta', 'color_range': (0.0, 2 * math.pi)},
)


ALIGNING_ACTIVE_BROWNIAN_PARTICLES_SOLVER = SDESolver(dt=0.05)


class PolarAlignmentInteraction(Interaction):
    """Alignment torque `theta_i' += gamma sum_j sin(theta_j - theta_i)` between close particles.

    The sum runs over every neighbour `j` within the interaction range `cutoff`, so the torque turns each particle
    towards the headings of its neighbours. It is a bird turning with its flock, or a bacterium aligning with others
    in a swarm.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the particles, with the positions `x` and the headings `theta`.

        gamma:
            The strength of the alignment.

        cutoff:
            The interaction range.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        gamma: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        cutoff: Annotated[float, RealSet.open(0, oo)] = 1.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.gamma = gamma
        self.cutoff = cutoff

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the torque on the heading of every particle of the target from its neighbours.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        theta = context.target.theta
        torque = neighbors(
            context.gamma * sin(context.target.other.theta - theta),
            neighborhood=Neighborhood('radius', {'radius': self.cutoff}),
        )
        self.laws_ = [RateLaw(theta.diff(context.t), torque)]


def _get_heading(member: SimpleNamespace) -> Expression:
    """Return the unit vector `exp(i theta)` of a member's heading.

    The vector lies in the complex plane.
    """
    return exp(I * member.theta)


def _get_polarization(s: SimpleNamespace) -> Expression:
    """Return the modulus of the mean heading, the polarization."""
    return abs(s.mean_heading)


class SwimmerElement(ActiveParticleElement):
    """Active particle drawn as a point coloured by its heading."""

    _visual = HEADINGS


class AligningActiveBrownianParticlesSystem(BaseSystem):
    """Active Brownian particles in a periodic box whose headings align.

    A particle aligns with its neighbours within `d0`.

    The heading of particle `i` follows `dtheta_i = gamma sum_{|x_j - x_i| < d0} sin(theta_j - theta_i) dt + sqrt(2 D_r)
    dW`, and the particle swims at the constant `speed` along it. In the mean-field approximation of the Fokker-Planck
    equation, the disordered state is unstable above the density `rho_c = 2 D_r / (gamma pi d0^2)`, so at a fixed
    density `rho` the particles move together when `gamma` exceeds `2 D_r / (pi d0^2 rho)`. The polarization `|<exp(i
    theta)>|` is near 0 in the disordered state and near 1 in the ordered one. The system has the positions
    `swimmers.x`, the headings `swimmers.theta`, and the observables `mean_heading` and `polarization`.

    Args:
        n_particles:
            The number of particles.

        size:
            The side of the periodic box.

        speed:
            The self-propulsion speed.

        gamma:
            The strength of the alignment.

        D_r:
            The rotational diffusion coefficient.

        d0:
            The interaction range.

        D_t:
            The translational diffusion coefficient.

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
        - Bertin 2021
        - Peruani, Deutsch, and Bär 2008
        - Chaté 2020
    """

    _topics = ('active matter', 'sde', 'flocking', 'alignment', 'pair interaction')

    def __init__(
        self,
        *,
        n_particles: int = 200,
        size: float = 20.0,
        speed: float = 1.0,
        gamma: float = 1.0,
        D_r: float = 0.1,
        d0: float = 1.0,
        D_t: float = 0.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (
            Observable('mean_heading', _get_heading, group='swimmers'),
            Observable('polarization', _get_polarization),
        ),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = ALIGNING_ACTIVE_BROWNIAN_PARTICLES_SOLVER,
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
        self.gamma = gamma
        self.D_r = D_r
        self.d0 = d0
        self.D_t = D_t

    def _build_system(self) -> System:
        """Return the system of active Brownian particles in a periodic box whose headings align."""
        rng = check_random_state(self.random_state)
        swimmers = SwimmerElement(
            'swimmers',
            x=rng.uniform(0.0, self.size, (self.n_particles, 2)),
            theta=rng.uniform(0.0, 2 * math.pi, self.n_particles),
            n_members=self.n_particles,
            space=ContinuousSpace(extent=(self.size, self.size), boundary='periodic'),
        )
        return System(
            self.label,
            elements=[swimmers],
            interactions=[
                PolarAlignmentInteraction('align', target='swimmers', gamma=self.gamma, cutoff=self.d0),
                ActiveDiffusionInteraction('diffusion', target='swimmers', D_t=self.D_t, D_r=self.D_r),
                SelfPropulsionInteraction('propulsion', target='swimmers', speed=self.speed),
            ],
        )


SYSTEM = 'aligning_active_brownian_particles'

box = rrb.Spatial2DView(
    origin='/swimmers',
    name='swimmers',
    # Points are drawn with y negated so that y points up, so the vertical range is mirrored.
    visual_bounds=rrb.VisualBounds2D(x_range=(0.0, 20.0), y_range=(-20.0, 0.0)),
    overrides={'swimmers': rr.Points2D.from_fields(radii=0.3).visualizer()},
)
blueprint = rrb.Blueprint(
    box,
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
system = AligningActiveBrownianParticlesSystem(gamma=1.0, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint)
trajectory = system.prepare().simulate(horizon=np.arange(101), observers=[observer])

# %%
# The alignment transition
# ------------------------
# The mean-field Fokker-Planck equation predicts that the disordered state is unstable when the alignment strength
# exceeds `gamma_c = 2 D_r / (pi d0^2 rho)`, which is about 0.13 here. The stationary polarization of short runs at
# several strengths should stay at the finite-size level, near `1 / sqrt(N)`, below the threshold, and rise towards
# one above it.

D_r, d0, density = 0.1, 1.0, 200 / 20.0**2
threshold = 2 * D_r / (math.pi * d0**2 * density)
strengths = np.array([0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0])
polarizations = []
for gamma in strengths:
    system_system = AligningActiveBrownianParticlesSystem(gamma=gamma, random_state=1)
    run = (
        system_system.set_params(solver=SDESolver(dt=0.05))
        .set_params(random_state=1)
        .prepare()
        .simulate(horizon=np.arange(151.0))
    )
    polarizations.append(np.abs(run.get_values('polarization')[75:]).mean())
fig, (series, transition) = plt.subplots(1, 2, figsize=(10, 4))
series.plot(trajectory.times, np.abs(trajectory.get_values('polarization')))
series.set_ylim(0, 1)
series.set_xlabel('time')
series.set_ylabel('polarization')
series.set_title(f'Ordering at gamma = 1.0 = {1 / threshold:.1f} gamma_c')
transition.plot(strengths / threshold, polarizations, 'o-', label='simulation')
transition.axvline(1.0, color='black', linestyle='--', label='mean-field threshold')
transition.axhline(1 / math.sqrt(200), color='grey', linestyle=':', label='1 / sqrt(N)')
transition.set_xscale('log')
transition.set_xticks([0.2, 0.5, 1.0, 2.0, 5.0], labels=['0.2', '0.5', '1', '2', '5'], minor=False)
transition.set_xticks([], minor=True)
transition.set_ylim(0, 1)
transition.set_xlabel('gamma / gamma_c')
transition.set_ylabel('stationary polarization')
transition.set_title('Polarization against the alignment strength')
transition.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and at one density and noise the polarization stays below 0.2
# at weak alignment and exceeds 0.6 at strong alignment.


def _stationary_polarization(trajectory, start):
    """Return the polarization of a trajectory averaged over its frames from `start` on."""
    return float(np.mean(np.abs(np.asarray(trajectory.get_values('polarization'))[start:])))


check_system(AligningActiveBrownianParticlesSystem(gamma=1.0, random_state=0))
polarizations = []
for gamma in (0.02, 1.0):
    aligning = AligningActiveBrownianParticlesSystem(n_particles=200, size=20.0, gamma=gamma, D_r=0.1, random_state=0)
    prepared = aligning.set_params(solver=SDESolver(dt=0.05)).prepare()
    run = prepared.set_params(random_state=0).prepare().simulate(horizon=np.arange(201.0))
    polarizations.append(_stationary_polarization(run, 100))
low, high = polarizations
assert low < 0.2
assert high > 0.6
