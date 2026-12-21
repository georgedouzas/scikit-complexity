"""Solver of the linear evolution `dx/dt = -i H x` of a pure state."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from ...types import Array
from ..problems import OperatorProblem
from ._operator import OperatorSolver


class UnitarySolver(OperatorSolver):
    """A solver of the linear evolution `dx/dt = -i H x` of a pure state.

    It uses QuTiP's `SESolver`, from the extra `physics-quantum`, and the generator laws of a system give `H`. The
    evolution keeps the norm of the state, so it suits closed quantum systems, and it rejects a system with
    dissipators. It appears in quantum mechanics, such as spin chains and quantum walks.

    Read more in the user guide, under Solvers.

    Args:
        atol:
            The absolute tolerance of the integrator.

        rtol:
            The relative tolerance of the integrator.

        nsteps:
            The largest number of internal steps between two frames.

        max_dimension:
            The largest dimension of the Hilbert space the solver accepts, which compiling checks.

    See Also:
        LindbladSolver: Solves the Lindblad master equation of an open system.
        JumpTrajectoriesSolver: Samples the master equation by random jumps of a pure state.

    Examples:
        >>> from skcomplex.core.engine.solvers import UnitarySolver
        >>> tags = UnitarySolver().get_tags()
        >>> sorted(tags.solver_tags.law_forms), sorted(tags.extras)
        (['operator'], ['physics-quantum'])
    """

    def _get_unsupported(self, problem: OperatorProblem) -> list[str]:
        """Return the dissipators or the density matrix of a problem.

        Unitary evolution does not run them.
        """
        if problem.dissipators:
            return ['dissipators, which need the lindblad or jump_trajectories solver']
        return [] if problem.pure else ['a density matrix, which needs the lindblad solver']

    def _create(self, p: Array) -> object:
        """Return QuTiP's Schrödinger solver at fixed parameters."""
        return self._load_qutip().SESolver(self._get_operator(self.operator_.generator, p), options=self._options)
