"""Define the compiler of quantum systems, with their generators and dissipators."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from .....core.engine.compile import OperatorCompiler
from .....core.engine.problems import BaseProblem
from .....core.engine.solvers import LindbladSolver


class QuantumCompiler(OperatorCompiler):
    """A compiler of quantum systems into problems of the operator form.

    It compiles as `OperatorCompiler` does, which adds every `GeneratorLaw` to the Hamiltonian and every
    `DissipatorLaw` to the dissipators of the master equation. A system runs with `LindbladSolver` unless it is given
    a solver. The Hilbert space of a subsystem names this compiler, so a system of quantum elements compiles with it by
    itself.

    Args:
        backend:
            The backend requested for the problem, which the operator form does not use.

        solver:
            The solver the problem runs on. A solver with a largest dimension of its own limits the Hilbert space.

        observables:
            The observables to compute at every frame, labelled by their path from the root.

        max_dimension:
            The largest dimension of the Hilbert space, for a solver without a largest dimension of its own.

    Examples:
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.systems.physics.common.quantum import QuantumCompiler, QubitElement
        >>> compiler = QuantumCompiler().prepare(System(elements=[QubitElement('q')])).apply()
        >>> compiler.problem_.dimensions, type(compiler.solver_).__name__
        ((2,), 'LindbladSolver')
    """

    def _get_solver(self, problem: BaseProblem) -> object:
        """Return `LindbladSolver`, the default solver of quantum systems.

        Args:
            problem:
                The compiled problem.

        Returns:
            solver:
                The master equation solver, which runs closed pure systems with the Schrödinger equation.
        """
        del problem
        return LindbladSolver()
