"""
# Hora and Tempus

Simon's fable, told by Meadows: two watchmakers build watches of 1000 parts and are interrupted by customers' calls.
Tempus assembles a watch in one go, so an interruption makes it fall to pieces. Hora builds stable subassemblies of
ten elements, so an interruption loses only the assembly in hand. Hierarchy wins by orders of magnitude.
"""

# %%
# The probability of an interruption is 1% per action, and the run lasts 20,000 actions. The default blueprint shows
# the progress and the finished watches of both watchmakers.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN
from sage.sets.real_set import RealSet

from shared.checks import check_system
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, UpdateLaw
from skcomplex.core.components.types import AgentViewProtocol
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, SystemView
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable, PerMember, Role


class WatchmakerView(AgentViewProtocol, Protocol):
    """View of a watchmaker of the Hora and Tempus fable, with its `progress`, `done` tasks, and `watches`."""

    progress: float
    done: float
    watches: float


class WatchmakerElement(Element):
    """Watchmaker who assembles a watch.

    The watch is a number of tasks of a number of actions each, which the assembly holds for every watchmaker.

    Args:
        label:
            The label of the watchmaker or the group.

        progress:
            The number of actions done on the task in hand, which an interruption undoes.

        done:
            The number of stable tasks done on the watch in hand.

        watches:
            The number of finished watches.

        n_members:
            The number of members, or `None` for one.
    """

    def __init__(
        self,
        label: str,
        *,
        progress: Annotated[object, NN] = 0.0,
        done: Annotated[object, NN] = 0.0,
        watches: Annotated[object, NN] = 0.0,
        n_members: int | None = None,
    ) -> None:
        super().__init__(label, n_members=n_members)
        self.progress = progress
        self.done = done
        self.watches = watches


class AssemblyInteraction(Interaction):
    """Assembly of the Hora and Tempus fable.

    There is one action per step, which an interruption can undo. Every step every watchmaker takes one action on the
    task in hand, unless a customer calls, with the probability `interruption`, and the unfinished task falls to pieces.
    A finished task is stable, and a watchmaker who finishes the last task of a watch sells it and starts the next one.

    Args:
        label:
            The label of the interaction.

        target:
            The path of the group of watchmakers.

        interruption:
            The probability that a watchmaker is interrupted at an action.

        task_size:
            The number of actions of a task of every watchmaker, the parts or subassemblies put together into a stable
            assembly.

        tasks:
            The number of tasks of a watch of every watchmaker.
    """

    _law_classes = (UpdateLaw,)

    def __init__(
        self,
        label: str,
        *,
        target: Role,
        interruption: Annotated[float, RealSet.closed(0, 1)] = 0.01,
        task_size: Annotated[npt.ArrayLike, PerMember('target'), NN] = 10.0,
        tasks: Annotated[npt.ArrayLike, PerMember('target'), NN] = 111.0,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.interruption = interruption
        self.task_size = task_size
        self.tasks = tasks

    def _prepare(self, s: SimpleNamespace) -> None:
        """Set the assembly rule.

        Args:
            s:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(s)
        self.laws_: list[BaseLaw] = [UpdateLaw(s, self._assemble)]

    def _assemble(self, system: SystemView) -> None:
        """Take one action of every watchmaker.

        An interruption undoes the task in hand instead.

        Args:
            system:
                The system.
        """
        interruption = system.get_parameter('interruption')
        for watchmaker in cast(list[WatchmakerView], system.get_agents(self.target)):
            if system.random_state.random() < interruption:
                watchmaker.progress = 0.0
                continue
            watchmaker.progress += 1.0
            if watchmaker.progress < system.get_parameter('task_size', watchmaker):
                continue
            watchmaker.progress = 0.0
            watchmaker.done += 1.0
            if watchmaker.done >= system.get_parameter('tasks', watchmaker):
                watchmaker.done = 0.0
                watchmaker.watches += 1.0


class WatchmakersSystem(BaseSystem):
    """Simon's fable of the watchmakers Hora and Tempus, told by Meadows.

    The watchmakers work with and without stable subassemblies. Both watchmakers build watches of `parts` parts. Tempus
    puts all of them together at once, so an interruption, a customer's call, makes the unfinished watch fall to pieces.
    Hora puts together stable subassemblies of `subassembly` elements, then assemblies of those, up to the whole watch,
    so an interruption loses only the assembly in hand. Hora has more actions to take, `parts - 1` divided by
    `subassembly - 1` tasks of `subassembly` actions each, 111 tasks of 10 actions for 1000 parts. A task of `k` actions
    interrupted with the probability `p` at every action takes `((1 - p)^-k - 1) / p` actions on average, so at
    `p = 0.01` Hora finishes a watch every 1173 steps and Tempus one every 2.3 million steps. The book tells the fable
    as a narrative, so the step of one action and the interruption at every action follow Simon's original telling.

    The system has the group `watchmakers`, Hora first and Tempus second.

    Args:
        parts:
            The number of parts of a watch, a power of `subassembly`.

        subassembly:
            The number of elements of a stable assembly of Hora.

        interruption:
            The probability that a watchmaker is interrupted at an action.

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
        - Simon 1962
        - Meadows 2008
    """

    _topics = ('hierarchy', 'agents', 'stable intermediate forms', 'interruptions')

    def __init__(
        self,
        *,
        parts: int = 1000,
        subassembly: int = 10,
        interruption: float = 0.01,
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
        self.parts = parts
        self.subassembly = subassembly
        self.interruption = interruption

    def _build_system(self) -> System:
        """Return the elements and interactions of the system."""
        hora_tasks = (self.parts - 1) // (self.subassembly - 1)
        assembly = AssemblyInteraction(
            'assembly',
            target='watchmakers',
            interruption=self.interruption,
            task_size=[float(self.subassembly), float(self.parts)],
            tasks=[float(hora_tasks), 1.0],
        )
        return System(
            self.label,
            elements=[WatchmakerElement('watchmakers', n_members=2)],
            interactions=[assembly],
        )


SYSTEM = 'watchmakers'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=100)
trajectory = WatchmakersSystem().prepare().simulate(observers=[observer], horizon=20000)

# %%
# Watches finished
# ----------------
# A task of `k` actions interrupted with the probability `p` per action takes `((1 - p)^-k - 1) / p` actions on
# average, so Hora should finish a watch every 1173 actions, while Tempus needs 2.3 million and finishes none.

times = np.asarray(trajectory.times)
watches = np.array([trajectory.get_agents('watchmakers', frame).values['watches'] for frame in range(len(times))])
progress = np.array([trajectory.get_agents('watchmakers', frame).values['progress'] for frame in range(len(times))])
fig, (finished, work) = plt.subplots(1, 2, figsize=(10, 4))
finished.plot(times, watches[:, 0], label='Hora')
finished.plot(times, watches[:, 1], label='Tempus')
finished.plot(times, times / (111 * (0.99**-10 - 1) / 0.01), ':', color='black', label='expected for Hora')
finished.set_xlabel('actions')
finished.set_ylabel('finished watches')
finished.set_title('Stable subassemblies pay')
finished.legend()
work.plot(times[:3000], progress[:3000, 1], label='Tempus, parts in hand')
work.set_xlabel('actions')
work.set_ylabel('parts')
work.set_title('Tempus starts over at every call')
work.legend()
fig.tight_layout()
plt.show()

# %%
# Checks
# ------
# The system works as every system of the library must, Hora finishes watches at the expected rate and Tempus none,
# both finish in their number of actions without interruptions, and the assembly holds the task sizes.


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


def _values(trajectory, group, name, frame=-1):
    """Return the values of an agent state at a frame."""
    frame = len(trajectory.times) - 1 if frame == -1 else frame
    return np.asarray(trajectory.get_agents(group, frame).values[name], dtype=np.float64)


check_system(WatchmakersSystem())

finished = _values(_run(WatchmakersSystem(), 20000), 'watchmakers', 'watches')
expected = 20000 / (111 * (0.99**-10 - 1) / 0.01)
assert abs(finished[0] - expected) <= 0.25 * expected
assert finished[1] == 0.0

calm = _run(WatchmakersSystem(interruption=0.0), 5550)
np.testing.assert_array_equal(_values(calm, 'watchmakers', 'watches'), [5.0, 5.0])

composite = WatchmakersSystem(interruption=0.0).prepare().system_
assert np.asarray(composite.get_params()['assembly__task_size']).tolist() == [10.0, 1000.0]
smaller = _run(composite.set_params(assembly__task_size=[10.0, 500.0]), 1000)
np.testing.assert_array_equal(_values(smaller, 'watchmakers', 'watches'), [0.0, 2.0])
