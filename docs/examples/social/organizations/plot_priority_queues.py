"""
# Barabási priority queues

A person keeps a list of two tasks and almost always executes the one of highest priority. Most tasks are done at
once, but a task of low priority can wait for thousands of steps, and the waiting times follow a power law with an
exponent near 1, as Barabási found for the timing of e-mails and letters.
"""

# %%
# The example builds `PriorityQueuesSystem` with two tasks, and the highest priority task is executed with
# probability 0.999 and a random task otherwise, so that waits are cut off near `1 / (1 - 0.999) = 1000` steps. It runs
# for 100000 steps, one task executed per step. The default blueprint shows the age of both tasks, sampled every 400
# steps: one task is executed at every step while the other ages along long ramps until a new task of even lower
# priority frees it.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, ClassVar, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.analysis import fit_law
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, Role, check_random_state


class TaskView(AgentViewProtocol, Protocol):
    """View of a task of the priority queue system.

    Its states and parameters are attributes.
    """

    priority: float
    age: float
    wait: float


class TaskElement(Element):
    """Task of the Barabási priority queue.

    It holds a priority, an age, and the waiting time when it was last executed.

    Args:
        label:
            The label of the agent or group.

        priority:
            The priority, uniform on 0 to 1 for a new task.

        age:
            The number of steps the task has waited.

        wait:
            The waiting time of the last task executed from this slot of the list.

        n_members:
            The number of members, or `None` for one.
    """

    _visual = ('histograms', {'color_by': 'age', 'shown': ('agents',)})

    def __init__(
        self,
        label: str,
        *,
        priority: Annotated[object, RealSet.closed_open(0, oo)] = 0.5,
        age: Annotated[object, NN] = 0.0,
        wait: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.priority = priority
        self.age = age
        self.wait = wait


class ExecutionInteraction(Interaction):
    """Execution of one task per step from the list of the Barabási system.

    The highest priority task is executed with probability `greed` and a random task otherwise. The executed task is
    replaced by a new task with a uniform random priority, and every other task ages by one step. The waiting time of
    the executed task is reported as `wait`, so the run records one waiting time per step.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of tasks.

        greed:
            The probability that the highest priority task is executed rather than a random one.
    """

    _draws = True

    _law_classes = (UpdateLaw,)

    _reports: ClassVar[tuple[str, ...]] = ('wait',)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        greed: Annotated[float, RealSet.closed(0, 1)] = 0.99999,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.greed = greed

    def _prepare(self, s: SimpleNamespace) -> None:
        """Set the execution rule.

        Args:
            s:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(s)
        self.laws_: list[BaseLaw] = [UpdateLaw(s, self._execute)]

    def _execute(self, system: SystemView) -> None:
        """Execute one task and replace it with a new one.

        Args:
            system:
                The system.
        """
        tasks = cast(list[TaskView], system.get_agents(self.target))
        if not tasks:
            return
        priorities = [task.priority for task in tasks]
        greedy = system.random_state.random() < system.get_parameter('greed')
        chosen = int(np.argmax(priorities)) if greedy else int(system.random_state.integers(len(tasks)))
        for index, task in enumerate(tasks):
            task.age += 1
            if index == chosen:
                task.wait, task.age, task.priority = task.age, 0.0, float(system.random_state.random())
                system.report('wait', task.wait)


class PriorityQueuesSystem(BaseSystem):
    """The Barabási priority queue.

    Its waiting times follow a power law as the choice becomes greedy. The system has the group `tasks` and the
    execution `execution`, which reports the waiting time of the task it executes at every step.

    Args:
        n_tasks:
            The length of the list of tasks.

        greed:
            The probability that the highest priority task is executed rather than a random one.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

        observables:
            The observables recorded at every frame.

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
        - Barabási 2005
        - Castellano, Fortunato, and Loreto 2009
    """

    _topics = ('queues', 'agents', 'bursts', 'power law')

    def __init__(
        self,
        *,
        n_tasks: int = 2,
        greed: float = 0.99999,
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
        self.n_tasks = n_tasks
        self.greed = greed

    def _build_system(self) -> System:
        """Return the components built from the model parameters."""
        priorities = check_random_state(self.random_state).random(self.n_tasks)
        tasks = TaskElement('tasks', priority=priorities, n_members=self.n_tasks)
        return System(
            self.label,
            elements=[tasks],
            interactions=[ExecutionInteraction('execution', target='tasks', greed=self.greed)],
        )


SYSTEM = 'priority_queues'

system = PriorityQueuesSystem(greed=0.999, random_state=0)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=400)
trajectory = system.prepare().simulate(observers=[observer], horizon=np.arange(100001.0))

# %%
# Distribution of waiting times
# -----------------------------
# The execution reports the waiting time of the task it executes at every step as `execution.wait`. Barabási's system
# gives a power law of exponent 1 for waits well below the cutoff of 1000 steps, so the fitted exponent of the waits
# from 2 to 300 steps should lie near 1, and the log-binned distribution should fall by about one decade per decade
# before it bends down past the cutoff.

waits = trajectory.get_values('execution.wait')[1:]
fit = fit_law(waits, kind_params={'discrete': True, 'minimum': 2, 'maximum': 300, 'n_resamples': 0})
edges = np.unique(np.logspace(0, np.log10(waits.max() + 1), 20).astype(int))
counts, _ = np.histogram(waits, edges)
density = counts / np.diff(edges) / len(waits)
centres = np.sqrt(edges[:-1] * edges[1:])
shown = density > 0
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.loglog(centres[shown], density[shown], 'o', label=f'{len(waits)} executed tasks')
guide = density[1] * (centres[1] / centres[1:]) ** fit.exponent
ax.loglog(centres[1:], guide, '--', color='gray', label=f'power law, fitted exponent {fit.exponent:.2f}')
ax.axvline(1000, color='C3', linewidth=1, label='cutoff 1 / (1 - greed)')
ax.set_xlabel('waiting time (steps)')
ax.set_ylabel('probability')
ax.set_title('Priority queues give heavy-tailed waiting times')
ax.legend()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, random execution gives a mean wait of two and greedy
# execution long waits, the execution reports every wait, and it holds the greed.


def _horizon(until, dt=None):
    """Return the frame times from 0 to `until` every `dt`, or `until` alone at the default spacing without `dt`."""
    if dt is None or until is None:
        return until
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _configured(system, **settings):
    """Return a system with the run settings it takes, keeping a seed it holds and leaving out empty settings."""
    accepted = system.get_params(deep=False)
    given = {
        name: value
        for name, value in settings.items()
        if name in accepted
        and value is not None
        and not (name == 'observables' and not value)
        and not (name == 'random_state' and accepted[name] is not None)
    }
    return system.set_params(**given) if given else system


def _run(system, until, *, dt=None):
    """Return the trajectory of a system prepared and run with a fixed random state and its tuned settings."""
    return _configured(system, random_state=0).prepare().simulate(_horizon(until, dt))


def _waits(trajectory, frames):
    """Return the waiting times of the tasks executed in a run of the priority queue."""
    waits = []
    for frame in range(1, frames + 1):
        values = trajectory.get_agents('tasks', frame).values
        waits += values['wait'][values['age'] == 0].tolist()
    return np.array(waits)


check_system(PriorityQueuesSystem(greed=0.999, random_state=0))

uniform = _waits(_run(PriorityQueuesSystem(greed=0.0, random_state=0), 2000), 2000)
assert abs(uniform.mean() - 2.0) <= 0.1 * 2.0
greedy = _waits(_run(PriorityQueuesSystem(random_state=0), 2000), 2000)
assert np.median(greedy) == 1
assert greedy.max() > 100

reported = _run(PriorityQueuesSystem(random_state=0), 500)
np.testing.assert_array_equal(reported.get_values('execution.wait')[1:], _waits(reported, 500))

composite = PriorityQueuesSystem(random_state=0).prepare().system_
assert composite.get_params()['execution__greed'] == 0.99999
uniform = _waits(_run(composite.set_params(execution__greed=0.0), 2000), 2000)
assert abs(uniform.mean() - 2.0) <= 0.1 * 2.0
