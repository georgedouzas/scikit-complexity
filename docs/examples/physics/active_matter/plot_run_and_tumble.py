"""
# Run and tumble

Bacteria such as E. coli swim in straight runs interrupted by tumbles, short events that send them off in a random
new direction. With tumbles at rate `0.1` per step a bacterium keeps its heading for ten steps on average, so over
short times it moves ballistically and over long times it diffuses. The view shows 100 bacteria in a periodic
square, each heading in its own direction.
"""

# %%
# The example builds `RunAndTumbleSystem` with speed `0.1` per step and tumble rate `0.1` in a square of side
# 10. The observer saves every step with the default blueprint, whose primary view shows the bacteria.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from shared.physics.active_matter_particles import ActiveBrownianParticlesSystem
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import UpdateLaw
from skcomplex.core.components.spaces import BaseSpace, ContinuousSpace
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Period, Role


class TumblerView(AgentViewProtocol, Protocol):
    """Run-and-tumble agent as rules see it.

    The agent has its point and its direction.

    Args:
        agent:
            The Mesa agent.

        stepper:
            The stepper that runs the system.
    """

    x: float
    y: float
    theta: float


class TumblerElement(Element):
    """Run-and-tumble agents at the points `x` and `y` of a periodic square, each with its direction `theta`.

    `RunAndTumbleInteraction` runs every agent straight and tumbles it to a random direction, as bacteria such as E.
    coli do. The direction wraps around the circle.

    Args:
        label:
            The label of the agent or group.

        x:
            The initial first coordinate, one per agent or shared.

        y:
            The initial second coordinate, one per agent or shared.

        theta:
            The initial direction, one per agent or shared.

        n_members:
            The number of agents, or `None` for one.

        space:
            The continuous space of the agents, or `None` for none.
    """

    _visual = ('agents', {'color_by': 'theta'})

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


class RunAndTumbleInteraction(Interaction):
    """Run of every agent along its direction, then a tumble to a random direction.

    Every step the agent moves `speed` along its direction in a periodic square, then tumbles with probability
    `1 - exp(-tumble_rate)` to a direction drawn uniformly, as bacteria swim and robots search.

    Args:
        label:
            The label of the interaction.

        target:
            The agents, with the points `x` and `y` and the direction `theta`.

        speed:
            The distance run per step, fixed during a run.

        tumble_rate:
            The rate of tumbles per step, fixed during a run.

        width:
            The side of the periodic square, fixed during a run.
    """

    _law_classes = (UpdateLaw,)
    _draws = True

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        speed: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        tumble_rate: Annotated[float, RealSet.closed_open(0, oo)] = 0.1,
        width: Annotated[float, RealSet.open(0, oo)] = 10.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.speed = speed
        self.tumble_rate = tumble_rate
        self.width = width

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the run and tumble of every agent as the rule.

        Args:
            context:
                The namespace of the target, the time `t`, and the parameters.
        """
        super()._prepare(context)
        self.laws_ = [UpdateLaw(context.target, self._run_and_tumble)]

    def _run_and_tumble(self, agent: TumblerView, system: SystemView) -> None:
        """Run one step along the direction, then tumble at random.

        Args:
            agent:
                The agent.

            system:
                The system.
        """
        agent.x = float(np.mod(agent.x + self.speed * math.cos(agent.theta), self.width))
        agent.y = float(np.mod(agent.y + self.speed * math.sin(agent.theta), self.width))
        if system.random_state.random() < -math.expm1(-self.tumble_rate):
            agent.theta = float(system.random_state.uniform(0.0, 2 * math.pi))


class RunAndTumbleSystem(BaseSystem):
    """Run-and-tumble agents in a periodic square.

    The agents diffuse with `v^2 (1 + q) / (4 (1 - q))` per step.

    The persistence `q = exp(-tumble_rate)` is the probability that an agent keeps its direction for one step. The
    system has the agent group `bacteria`.

    Args:
        n_agents:
            The number of agents.

        speed:
            The distance run per step.

        tumble_rate:
            The rate of tumbles per step.

        size:
            The side of the periodic square.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or generator of the initial positions and directions.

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
        - Berg 2004
        - Bechinger et al. 2016
    """

    _topics = ('active matter', 'agents', 'bacteria', 'self-propulsion')

    def __init__(
        self,
        *,
        n_agents: int = 100,
        speed: float = 0.1,
        tumble_rate: float = 0.1,
        size: float = 10.0,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (),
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
        self.n_agents = n_agents
        self.speed = speed
        self.tumble_rate = tumble_rate
        self.size = size

    def _build_system(self) -> System:
        """Return the system of run-and-tumble agents in a periodic square."""
        positions, angles = ActiveBrownianParticlesSystem._get_swimmers(self.n_agents, self.size, self.random_state)
        bacteria = TumblerElement(
            'bacteria',
            x=positions[:, 0],
            y=positions[:, 1],
            theta=angles,
            n_members=self.n_agents,
            space=ContinuousSpace(extent=(self.size, self.size), boundary='periodic'),
        )
        run = RunAndTumbleInteraction(
            'run',
            target='bacteria',
            speed=self.speed,
            tumble_rate=self.tumble_rate,
            width=self.size,
        )
        return System(self.label, elements=[bacteria], interactions=[run])


SYSTEM = 'run_and_tumble'

system = RunAndTumbleSystem(random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=1)
trajectory = system.prepare().simulate(observers=[observer], horizon=299)

# %%
# Persistent random walk
# ----------------------
# A run keeps its heading for one more step with probability `q = exp(-rate)`, so the headings of steps `k` apart
# correlate as `q^k` and the mean squared displacement after `n` steps of length `v` is
# `v^2 (n (1 + q) / (1 - q) - 2 q (1 - q^n) / (1 - q)^2)`: ballistic, `v^2 n^2`, for few steps and diffusive with
# `D = v^2 (1 + q) / (4 (1 - q))` per step after many. Bacteria in a box far larger than their excursions should
# follow it for two tumble rates.

fig, ax = plt.subplots(figsize=(7, 4))
steps = np.arange(1, 301)
for rate, color in ((0.1, 'tab:blue'), (1.0, 'tab:orange')):
    run = (
        RunAndTumbleSystem(n_agents=500, tumble_rate=rate, size=1e5, random_state=1)
        .prepare()
        .simulate(horizon=np.arange(301.0))
    )
    positions = np.stack([run.get_agents('bacteria', frame).locations for frame in range(301)])
    squared = np.mean(np.sum((positions[1:] - positions[0]) ** 2, axis=-1), axis=1)
    q = np.exp(-rate)
    exact = 0.01 * (steps * (1 + q) / (1 - q) - 2 * q * (1 - q**steps) / (1 - q) ** 2)
    ax.loglog(steps, squared, 'o', markersize=3, color=color, label=f'simulation, rate = {rate}')
    ax.loglog(steps, exact, color=color, label=f'persistent walk, q = {q:.2f}')
ax.set_xlabel('steps n')
ax.set_ylabel('mean squared displacement')
ax.set_title('Runs are ballistic, many tumbles make diffusion')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the agents diffuse with the persistence of their runs,
# `v^2 (1 + q) / (4 (1 - q))` per step, within 15 percent.


def _long_time_slope(times, displacements, start):
    """Return the slope of the mean squared displacement against time after a start index."""
    squared = ((displacements - displacements[0]) ** 2).sum(axis=-1).mean(axis=-1)
    return np.polyfit(times[start:], squared[start:], 1)[0]


check_system(RunAndTumbleSystem(random_state=0))
run = RunAndTumbleSystem(n_agents=200, random_state=0).prepare().simulate(horizon=200)
positions = np.array([run.get_agents('bacteria', frame).locations for frame in range(len(run.times))])
steps = np.diff(positions.astype(float), axis=0)
steps -= 10.0 * np.rint(steps / 10.0)
paths = np.concatenate([np.zeros((1, *steps.shape[1:])), np.cumsum(steps, axis=0)])
persistence = np.exp(-0.1)
expected = 0.01 * (1 + persistence) / (4 * (1 - persistence))
assert math.isclose(_long_time_slope(run.times, paths, 50) / 4, expected, rel_tol=0.15)
