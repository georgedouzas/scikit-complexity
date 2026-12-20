"""Solver of the linear evolution `dx/dt = -i H x` of a pure state."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


from ...types import Array
from ..problems import OperatorProblem
from ._operator import OperatorSolver


class UnitarySolver(OperatorSolver):
    """A solver of the linear evolution `dx/dt = -i H x` of a pure state.

    It uses QuTiP's `SESolver`.

    Choose it for closed quantum systems. It appears in quantum mechanics, such as spin chains and quantum walks.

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
        >>> from skcomplex.core.components.laws import GeneratorLaw
        >>> from skcomplex.core.components.laws.utils import local_operator
        >>> from skcomplex.core.engine.compile import OperatorCompiler
        >>> from skcomplex.core.engine.solvers import UnitarySolver
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.core.types import Observable
        >>> pauli = {'x': (np.array([[0, 1], [1, 0]]), True), 'z': (np.diag([1, -1]), True),
        ...     'minus': (np.array([[0, 0], [1, 0]]), False)}
        >>> qubit = SimpleNamespace(dimension=2, operators=pauli, basis={'up': 0, 'down': 1}, display='z',
        ...     _get_compiler=OperatorCompiler)
        >>> q = Element('q', values={'psi': 'up', 'hilbert': qubit})
        >>> z = [Observable('z', element='q', variable='z')]
        >>> flip = Interaction('flip', roles={'target': 'q'},
        ...     laws=lambda s: [GeneratorLaw(local_operator(s.target.psi, 'x') / 2)])
        >>> system = System(elements=[q], interactions=[flip], solver=UnitarySolver(), observables=z)
        >>> float(round(system.prepare().simulate(horizon=[np.pi]).get_values('q.z')[-1], 6))
        -1.0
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
