"""
# Cucker-Smale flocking

Every bird steers its velocity towards the velocities of all the others, with weights `K / (1 + r^2)^beta` that
fade with the distance `r`. Started with random positions and velocities, the birds first scatter, then their
velocities converge to the common mean velocity, which is conserved, and the flock moves on as a rigid formation.
The view shows 50 birds, which end up crossing the plane together.
"""

# %%
# The example builds `CuckerSmaleFlockingSystem` with coupling `K = 1` and decay exponent `beta = 0.25`. The
# fourth-order Runge-Kutta stepper takes steps of 0.05 and the observer saves every frame of 0.1 with the default
# blueprint, whose primary view shows the birds.

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.general.elements import PointElement
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import RateLaw
from skcomplex.core.components.laws.utils import neighbors
from skcomplex.core.components.spaces import ContinuousSpace, Neighborhood
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, RungeKuttaSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state

CUCKER_SMALE_FLOCKING_SOLVER = RungeKuttaSolver(dt=0.05)


class CuckerSmaleAlignmentInteraction(Interaction):
    """Cucker-Smale alignment, `x_i'' += K / N sum_j psi(r_ij) (x_j' - x_i')` with `psi(r) = (1 + r^2)^(-beta)`.

    Every member pulls its velocity `x'` towards those of the members within the cutoff, with a weight that decays with
    their distance. It is a flock of birds, a school of fish, or a fleet of drones that agree on a heading.

    Args:
        label:
            The label of the interaction, unique among the components of its system.

        target:
            The path of the group of agents.

        cutoff:
            The distance beyond which pairs do not align, large for the all-to-all system.

        K:
            The strength of the alignment.

        beta:
            The decay exponent of the weight.

        n_agents:
            The number of agents `N` that normalizes the alignment.
    """

    _law_classes = (RateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        cutoff: float = 1.0,
        K: Annotated[float, RealSet.closed_open(0, oo)] = 1.0,
        beta: Annotated[float, RealSet.closed_open(0, oo)] = 0.25,
        n_agents: int = 1,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.cutoff = cutoff
        self.K = K
        self.beta = beta
        self.n_agents = n_agents

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the pull of the velocity of every agent towards those of the others.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        s, t = context.target, context.t
        separation = s.x - s.other.x
        weight = (1 + separation.dot_product(separation)) ** (-context.beta)
        pull = neighbors(
            weight * (s.other.x.diff(t) - s.x.diff(t)),
            neighborhood=Neighborhood('radius', {'radius': self.cutoff}),
        )
        self.laws_ = [RateLaw(s.x.diff(t, 2), context.K / self.n_agents * pull)]


class BirdElement(PointElement):
    """Point drawn at its position and coloured by its velocity."""

    _visual = ('points', {'position': 'x', 'color_by': "x'", 'states': ()})


class CuckerSmaleFlockingSystem(BaseSystem):
    """Cucker-Smale flocking.

    Every agent aligns its velocity with all others, weighted by distance.

    The mean velocity is conserved, and for `beta <= 1/2` the velocities converge to it from any start. The system has
    the positions `birds.x` and velocities `birds.x'`.

    Args:
        n_agents:
            The number of agents.

        K:
            The coupling strength.

        beta:
            The decay exponent of the communication weight.

        size:
            The side of the square in which the agents start.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial positions and velocities.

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
            The solver of the problem: `'auto'` for Runge-Kutta 4 with the step 0.05, the name of a solver, or a solver.

        solver_params:
            The arguments of the solver a name gives, or `None` for its defaults.

        backend:
            The backend that evaluates the compiled functions: `'auto'` for the one the system chooses, the name of a
            backend, such as `'numba'`, or a backend.

        backend_params:
            The arguments of the backend a name gives, or `None` for its defaults.

    References:
        - Cucker and Smale 2007
        - Vicsek and Zafeiris 2012
        - Bellomo et al. 2017
    """

    _topics = ('flocking', 'ode', 'alignment', 'pair interaction')

    def __init__(
        self,
        *,
        n_agents: int = 50,
        K: float = 1.0,
        beta: float = 0.25,
        size: float = 10.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
        invariants: Mapping[str, float] | None = None,
        bindings: Mapping[str, tuple[str, str]] | None = None,
        learning: str | None = None,
        learning_params: Mapping[str, object] | None = None,
        solver: BaseSolver | str = CUCKER_SMALE_FLOCKING_SOLVER,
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
        self.n_agents = n_agents
        self.K = K
        self.beta = beta
        self.size = size

    def _build_system(self) -> System:
        """Return agents at random places and velocities that align with all others."""
        rng = check_random_state(self.random_state)
        plane = ContinuousSpace(n_dim=2)
        birds = BirdElement(
            'birds',
            x=rng.uniform(0.0, self.size, (self.n_agents, 2)),
            values={"x'": rng.normal(0.0, 1.0, (self.n_agents, 2))},
            n_members=self.n_agents,
            space=plane,
        )
        alignment = CuckerSmaleAlignmentInteraction(
            'align',
            target='birds',
            cutoff=1e6,
            K=self.K,
            beta=self.beta,
            n_agents=self.n_agents,
        )
        return System(
            self.label,
            elements=[birds],
            interactions=[alignment],
            space=plane,
        )


SYSTEM = 'cucker_smale_flocking'

solver = RungeKuttaSolver(dt=0.05)
system = CuckerSmaleFlockingSystem(random_state=0, solver=solver).prepare()
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.simulate(horizon=np.arange(201) * 0.1, observers=[observer])

# %%
# Unconditional flocking
# ----------------------
# Cucker and Smale proved that for `beta < 1/2` the spread of the velocities about their mean decays to zero for every
# initial condition, exponentially once the flock has a bounded diameter, while the mean velocity stays constant. For
# larger `beta` the weights fade fast and a flock that starts spread out can break up. The velocity spread should
# fall exponentially for `beta = 0.25`, and much more slowly, or not to zero, for `beta = 1.5`.

fig, ax = plt.subplots(figsize=(7, 4))
for beta, color in ((0.25, 'tab:blue'), (1.5, 'tab:orange')):
    flock = CuckerSmaleFlockingSystem(beta=beta, random_state=1, solver=solver).prepare()
    run = flock.simulate(horizon=np.arange(121) * 0.5)
    velocities = run.get_values("birds.x'")
    spread = np.sqrt(np.mean(np.sum((velocities - velocities.mean(axis=1, keepdims=True)) ** 2, axis=-1), axis=1))
    ax.semilogy(run.times, spread, color=color, label=f'beta = {beta}')
ax.set_xlabel('time t')
ax.set_ylabel('velocity spread about the mean')
ax.set_title('Velocities align for beta < 1/2')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the velocities converge to their conserved mean.

check_system(CuckerSmaleFlockingSystem(random_state=0, solver=solver))
velocities = CuckerSmaleFlockingSystem(random_state=0).prepare().simulate(np.arange(21.0)).get_values("birds.x'")
assert np.allclose(velocities[-1].mean(axis=0), velocities[0].mean(axis=0), atol=1e-6)
assert velocities[-1].std(axis=0).max() < 1e-2 * velocities[0].std(axis=0).min()
