"""Solver that samples the master equation by jumps of a pure state."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT


import numpy as np

from ...errors import SolverError
from ...types import Array
from ._operator import OperatorSolver

MAX_SEED = 2**32
PURITY_TOLERANCE = 1e-8


class JumpTrajectoriesSolver(OperatorSolver):
    """A solver that samples the master equation by random jumps of a pure state.

    It uses QuTiP's `MCSolver`. Every run is one trajectory, whose jumps are drawn from the simulation's random number
    generator, so a seeded run is reproducible. A problem stored as a density matrix records the projector on the pure
    state of every frame.

    Choose it for large open quantum systems, where averaging pure states costs less than the density matrix. It appears
    in quantum optics, such as the photon counts of a cavity.

    Args:
        atol:
            The absolute tolerance of the integrator.

        rtol:
            The relative tolerance of the integrator.

        nsteps:
            The largest number of internal steps between two frames.

    Raises:
        SolverError:
            The initial state is a mixed density matrix.

    Examples:
        >>> import numpy as np
        >>> from types import SimpleNamespace
        >>> from skcomplex.core.components.elements import Element
        >>> from skcomplex.core.components.interactions import Interaction
        >>> from skcomplex.core.components.laws import DissipatorLaw
        >>> from skcomplex.core.components.laws.utils import local_operator
        >>> from skcomplex.core.engine.compile import OperatorCompiler
        >>> from skcomplex.core.engine.solvers import JumpTrajectoriesSolver
        >>> from skcomplex.core.systems import System
        >>> from skcomplex.core.types import Observable
        >>> pauli = {'x': (np.array([[0, 1], [1, 0]]), True), 'z': (np.diag([1, -1]), True),
        ...     'minus': (np.array([[0, 0], [1, 0]]), False)}
        >>> qubit = SimpleNamespace(dimension=2, operators=pauli, basis={'up': 0, 'down': 1}, display='z',
        ...     _get_compiler=OperatorCompiler)
        >>> q = Element('q', values={'psi': 'up', 'hilbert': qubit})
        >>> z = [Observable('z', element='q', variable='z')]
        >>> decay = Interaction('decay', roles={'target': 'q'},
        ...     laws=lambda s: [DissipatorLaw(local_operator(s.target.psi, 'minus'), 1.0)])
        >>> solver = JumpTrajectoriesSolver()
        >>> system = System(elements=[q], interactions=[decay], observables=z, solver=solver, random_state=0)
        >>> float(system.prepare().simulate(horizon=np.arange(21.0)).get_values('q.z')[-1])
        -1.0
    """

    def _create(self, p: Array) -> object:
        """Return QuTiP's Monte Carlo solver at fixed parameters."""
        problem = self.operator_
        generator = self._get_operator(problem.generator, p)
        collapses = [self._get_operator(terms, p) for terms in problem.dissipators]
        return self._load_qutip().MCSolver(generator, c_ops=collapses, options=self._options)

    def _start_state(self, x: Array) -> object:
        """Return the pure state a trajectory starts from.

        It is the eigenvector of a pure density matrix.
        """
        problem = self.operator_
        state = problem._get_state_of(x)
        if problem.pure:
            return self._get_ket(state)
        weights, vectors = np.linalg.eigh(state)
        if abs(weights[-1] - 1) > PURITY_TOLERANCE:
            error_msg = (
                f'Operator trajectories start from a pure state, but the state has purity {np.sum(weights**2):.6g}. '
                'Use the lindblad solver for mixed states.'
            )
            raise SolverError(error_msg)
        return self._get_ket(vectors[:, -1])

    def _start(self, x: Array, t: float) -> None:
        """Start the Monte Carlo solver from a state at a time.

        Its seed is drawn from the random number generator.
        """
        self.solver_.start(self._start_state(x), t, seed=int(self.random_state_.integers(MAX_SEED)))
