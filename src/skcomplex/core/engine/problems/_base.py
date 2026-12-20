"""Define the bases of what a system compiles to."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from dataclasses import dataclass

import numpy as np

from ...base import BaseConfig
from ...errors import ValidationError
from ._run_state import RunState


class BaseKernel(BaseConfig[object, RunState]):
    """An abstract kernel, a compiled piece of a problem that a solver evaluates.

    A kernel is a law turned into numbers, such as the matrix of a coupling between two qubits that a solver multiplies
    by the state. It stores what the compiler built in its constructor, such as compiled functions and the indices they
    read. `prepare(problem)` checks them and sets what a run needs, and `apply(state)` acts at a `RunState`, the time,
    the state, the parameters, and the random generator, and keeps what it computes, such as the next state, in
    `values_`. A new kind of law comes with a subclass, the pass that builds it, and a solver that runs it, as for the
    jumps of molecules, the moves of spins, and the trades of agents.

    Read more in the user guide, under Extend the library.

    Attributes:
        values_:
            What the last run computed. Each kernel narrows its type.

    See Also:
        RunState: The state of a run a kernel acts at.
        OperatorKernel: A kernel of a matrix on a Hilbert space.

    Examples:
        >>> from skcomplex.core.engine.problems import BaseKernel
        >>> import numpy as np
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.engine.compile import OperatorCompiler
        >>> from skcomplex.core.systems import System
        >>> class Qubit:
        ...     dimension, basis, display = 2, {'up': 0, 'down': 1}, 'z'
        ...     operators = {'z': (np.diag([1.0, -1.0]), True)}
        ...     def _get_compiler(self):
        ...         return OperatorCompiler()
        >>> system = System(elements=[Element('a', values={'psi': 'up', 'hilbert': Qubit()})])
        >>> problem = OperatorCompiler().prepare(system).apply().problem_
        >>> isinstance(problem.generator[0], BaseKernel)
        True
    """

    values_: object

    def _prepare(self, context: object | None) -> None:
        """Derive nothing from the context, since a kernel prepares nothing."""

    @staticmethod
    def _get_state_of(inputs: RunState | None) -> RunState:
        """Return the state a kernel runs at, raising an error when none is passed."""
        if inputs is None:
            error_msg = 'A kernel runs at a state. Pass a `RunState` to `apply`.'
            raise ValidationError(error_msg)
        return inputs

    @staticmethod
    def _get_generator_of(state: RunState) -> np.random.Generator:
        """Return the random number generator of a state."""
        if state.random_state is None:
            error_msg = 'The kernel draws random numbers. Pass a state with a random number generator.'
            raise ValidationError(error_msg)
        return state.random_state


class BaseSearch(BaseConfig[None, RunState]):
    """An abstract search of the neighbours of members at a state.

    A search finds the neighbours a kernel reads at a state, such as the atoms of a gas within a radius of each atom. It
    stores the entries and the neighbourhood it reads in its constructor, and `apply(state)` keeps the neighbours at a
    `RunState` in `pairs_`, as the row starts and the neighbours of every member, or the members of every pair. It
    finds the atoms near an atom, the birds a bird sees, and the people a walker meets.

    Read more in the user guide, under Extend the library.

    Attributes:
        pairs_:
            The neighbours of the last run. Each search narrows its type.

    See Also:
        BaseKernel: Reads the neighbours a search finds.

    Examples:
        >>> from skcomplex.core.engine.problems import BaseSearch
        >>> from skcomplex.core.engine.problems._neighbor_search import NeighborSearch
        >>> issubclass(NeighborSearch, BaseSearch)
        True
    """

    pairs_: object

    def _prepare(self, context: None) -> None:
        """Derive nothing from the context, since a search prepares nothing."""

    @staticmethod
    def _get_state_of(inputs: RunState | None) -> RunState:
        """Return the state a search runs at, raising an error when none is passed."""
        if inputs is None:
            error_msg = 'A search runs at a state. Pass a `RunState` to `apply`.'
            raise ValidationError(error_msg)
        return inputs


class BasePrinter[ContextT, InputT](BaseConfig[ContextT, InputT]):
    """An abstract printer, which writes Sage expressions as code of a language.

    A printer stores its target in its constructor, `prepare(symbols)` takes the symbols the code reads, in order, and
    `apply(expressions)` keeps the code of the expressions, or a function that evaluates them, in `code_`, such as
    `'3*_cse0'` for `3 * (x + 1) ** 2`. A printer names the types of the symbols and expressions it takes, which differ
    between targets. Printers write the laws of a reaction for NumPy, of a gas for Numba, and of a pair energy for
    LAMMPS.

    Read more in the user guide, under Extend the library.

    Attributes:
        code_:
            The code of the last run. Each printer narrows its type.

    See Also:
        ExpressionPrinter: Prints for NumPy, Numba, and LAMMPS.

    Examples:
        >>> from skcomplex.core.engine.problems import BasePrinter, ExpressionPrinter
        >>> isinstance(ExpressionPrinter(), BasePrinter)
        True
    """

    code_: object


@dataclass(frozen=True)
class BaseRecord:
    """An abstract record of something that happened during a run.

    A record holds what happened at one time of a run, such as an event, a cascade, or a renewal, with the readers
    `label`, the name of what happened, and `time`, when it happened. A run keeps them in `TrajectoryResult.events`,
    such as the jumps of walkers, the bounces of a ball, and the avalanches of a sandpile.

    Read more in the user guide, under Analyse.

    See Also:
        TrajectoryResult: Holds the records of a run in its events.

    Examples:
        >>> from skcomplex.core.engine.problems import BaseRecord
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import JumpLaw
        >>> from skcomplex.core.components.laws.utils import draw
        >>> from skcomplex.core.systems import System
        >>> def laws(s):
        ...     step = {s.target.x: s.target.x + draw('step', 'norm')}
        ...     return [JumpLaw(waiting=draw('wait', 'pareto', b=0.5), reset=step, label='jumps')]
        >>> jumps = Interaction('jumps', roles={'target': 'walkers'}, laws=laws)
        >>> walkers = Element('walkers', values={'x': 0.0}, n_members=3)
        >>> system = System(elements=[walkers], interactions=[jumps], random_state=0)
        >>> trajectory = system.prepare().simulate(horizon=10)
        >>> isinstance(trajectory.events[0], BaseRecord), trajectory.events[0].label
        (True, 'jumps')
    """
