"""Solver of the Lindblad master equation with QuTiP's `MESolver`."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from ...types import Array
from ._operator import OperatorSolver


class LindbladSolver(OperatorSolver):
    """A solver of the Lindblad master equation with the `MESolver` of QuTiP.

    Pure closed systems are solved with `SESolver`. It is the default solver of quantum systems. A system without
    dissipators that starts in a pure state follows the linear evolution `dx/dt = -i H x`, which is the master equation
    without dissipators.

    Choose it for open quantum systems small enough to hold the density matrix. It appears in quantum optics and in the
    decoherence of qubits.

    Args:
        atol:
            The absolute tolerance of the integrator.

        rtol:
            The relative tolerance of the integrator.

        nsteps:
            The largest number of internal steps between two frames.

    Examples:
        >>> import numpy as np
        >>> from types import SimpleNamespace
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import DissipatorLaw
        >>> from skcomplex.core.components.laws.utils import local_operator
        >>> from skcomplex.core.engine.compile import OperatorCompiler
        >>> from skcomplex.core.engine.solvers import LindbladSolver
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.core.types import Observable
        >>> pauli = {'x': (np.array([[0, 1], [1, 0]]), True), 'z': (np.diag([1, -1]), True),
        ...     'minus': (np.array([[0, 0], [1, 0]]), False)}
        >>> qubit = SimpleNamespace(dimension=2, operators=pauli, basis={'up': 0, 'down': 1}, display='z',
        ...     _get_compiler=OperatorCompiler)
        >>> q = Element('q', values={'psi': 'up', 'hilbert': qubit})
        >>> z = [Observable('z', element='q', variable='z')]
        >>> decay = Interaction('decay', roles={'target': 'q'},
        ...     laws=lambda s: [DissipatorLaw(local_operator(s.target.psi, 'minus'), 0.5)])
        >>> system = System(elements=[q], interactions=[decay], solver=LindbladSolver(), observables=z)
        >>> values = system.prepare().simulate(horizon=np.arange(3.0)).get_values('q.z')
        >>> bool(abs((1 + values[-1]) / 2 - np.exp(-1.0)) < 1e-6)
        True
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
