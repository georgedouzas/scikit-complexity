"""Watchmaker systems: Simon's fable of Hora and Tempus.

They assemble watches with and without stable subassemblies.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Annotated, Protocol, cast

import numpy as np
import numpy.typing as npt
from sage.all__sagemath_symbolics import NN
from sage.sets.real_set import RealSet

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, UpdateLaw
from ....core.components.types import AgentViewProtocol
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver, SystemView
from ....core.systems import BaseSystem, System
from ....core.types import Observable, PerMember, Role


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

    Examples:
        >>> from skcomplex.systems.social.organizations import WatchmakerElement
        >>> WatchmakerElement('watchmakers', n_members=2).n_members
        2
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

    Examples:
        >>> from skcomplex.systems.social.organizations import AssemblyInteraction
        >>> AssemblyInteraction('assembly', target='watchmakers').interruption
        0.01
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

    `simulate()` runs to time 5000 by default, in frames at the default spacing of its form.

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

    Examples:
        >>> from skcomplex.systems.social.organizations import WatchmakersSystem
        >>> WatchmakersSystem().prepare().system_.elements[0].n_members
        2
    """

    _horizon = 5000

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
