"""Solver of the Lindblad master equation with QuTiP's `MESolver`."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from ...types import Array
from ._operator import OperatorSolver


class LindbladSolver(OperatorSolver):
    """A solver of the Lindblad master equation with the `MESolver` of QuTiP.

    It is the default solver of quantum systems, from the extra `physics-quantum`. Pure closed systems are solved with
    `SESolver`, since a system without dissipators that starts in a pure state follows the linear evolution
    `dx/dt = -i H x`, which is the master equation without dissipators. It suits open quantum systems small enough to
    hold the density matrix. It appears in quantum optics and in the decoherence of qubits.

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
        UnitarySolver: Solves the linear evolution of a pure state.
        JumpTrajectoriesSolver: Samples the master equation by random jumps of a pure state.

    Examples:
        >>> from skcomplex.core.engine.solvers import LindbladSolver
        >>> solver = LindbladSolver(atol=1e-10, nsteps=5000)
        >>> solver.atol, solver.nsteps
        (1e-10, 5000)
    """

    def _create(self, p: Array) -> object:
        """Return QuTiP's master equation solver.

        A pure closed problem gets its Schrödinger solver.
        """
        problem = self.operator_
        generator = self._get_operator(problem.generator, p)
        if problem.pure:
            return self._load_qutip().SESolver(generator, options=self._options)
        collapses = [self._get_operator(terms, p) for terms in problem.dissipators]
        return self._load_qutip().MESolver(generator, c_ops=collapses, options=self._options)
