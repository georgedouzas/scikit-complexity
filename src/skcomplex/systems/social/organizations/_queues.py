"""Queue systems: tasks executed by priority, whose waiting times are heavy tailed."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, ClassVar, Protocol, cast

import numpy as np
from sage.all__sagemath_symbolics import NN, oo
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.systems import BaseSystem, System
from ....core.types import Observable, Role, check_random_state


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

    Examples:
        >>> from skcomplex.systems.social.organizations import TaskElement
        >>> group = TaskElement('tasks', priority=[0.2, 0.7], n_members=2)
        >>> group.label, type(group).__name__, group.n_members
        ('tasks', 'TaskElement', 2)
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

    Examples:
        >>> from skcomplex.systems.social.organizations import ExecutionInteraction
        >>> ExecutionInteraction('execution', target='tasks', greed=0.5).greed
        0.5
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

    `simulate()` runs to time 200 by default, in frames at the default spacing of its form.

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

    Examples:
        >>> from skcomplex.systems.social.organizations import PriorityQueuesSystem
        >>> PriorityQueuesSystem(n_tasks=3, random_state=0).prepare().system_.elements[0].n_members
        3
    """

    _horizon = 200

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
