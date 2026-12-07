"""Base class of solvers that translate a compiled problem."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from abc import abstractmethod

from ...errors import BackendError, ContextError
from ..problems import Problem
from ._solver import Solver


class ExternalSolver(Solver):
    """An abstract solver that runs a compiled problem in another program.

    It translates the problem for an outside library, such as Mesa for agents or LAMMPS for atoms. Before the first
    frame `prepare` checks every element, interaction, and law, and raises one error that lists everything the library
    cannot run. A subclass writes the private methods `_get_name`, `_get_form`, `_unsupported`, `_build`, and
    `_advance`. It runs the traders of a market, the atoms of a liquid, and the birds of a flock in tools made for them.

    Read more in the user guide, under Solvers.

    See Also:
        MesaSolver: Runs agents in Mesa.
        LammpsSolver: Runs particles in LAMMPS.

    Examples:
        >>> from skcomplex.core.engine.solvers import ExternalSolver, MesaSolver
        >>> isinstance(MesaSolver(), ExternalSolver)
        True
    """

    @classmethod
    def _get_name(cls) -> str:
        """Return the name of the library the solver wraps.

        Returns:
            name:
                The name of the library.

        Raises:
            NotImplementedError:
                The subclass does not implement the hook.
        """
        raise NotImplementedError

    @abstractmethod
    def _get_unsupported(self, problem: Problem) -> list[str]:
        """Return a description of every component of a problem the library cannot run.

        The components are elements, interactions, or laws.

        Args:
            problem:
                The compiled problem.

        Returns:
            unsupported:
                One description per unsupported item, empty when the problem is supported.

        Raises:
            NotImplementedError:
                The subclass does not implement the method.
        """
        raise NotImplementedError

    @abstractmethod
    def _build(self, problem: Problem) -> None:
        """Build the library system of a supported problem.

        Its seeds are drawn from the generator `random_state_`.

        Args:
            problem:
                The compiled problem.

        Raises:
            NotImplementedError:
                The subclass does not implement the method.
        """
        raise NotImplementedError

    def _prepare(self, context: Problem | None) -> None:
        """Check that the library supports a problem and build its system.

        Args:
            context:
                The compiled problem.

        Raises:
            ContextError:
                No problem is passed.

            BackendError:
                The problem has a form, a complex state, an element, an interaction, or a law the library cannot run.
        """
        if context is None:
            error_msg = f'{type(self).__name__} prepares on a compiled problem. Pass the problem to `prepare`.'
            raise ContextError(error_msg)
        problem = context
        tags = self.get_tags().solver_tags
        forms = set() if tags is None else {tags.form, *tags.other_forms}
        unsupported = [] if problem.form in forms else [f'the {problem.form} form']
        unsupported += [f'the complex state {entry.name}' for entry in problem.states.entries if entry.is_complex]
        unsupported += self._get_unsupported(problem)
        if unsupported:
            items = '; '.join(unsupported)
            error_msg = f'The {self._get_name()} backend cannot run this system. Unsupported: {items}.'
            raise BackendError(error_msg)
        super()._prepare(problem)
        self._build(problem)
