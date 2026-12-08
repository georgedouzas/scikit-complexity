"""Evolution systems: the linear replicator flow of a given matrix.

The shares of the types grow linearly with a matrix and are renormalised, as in quasispecies and catalytic networks.
"""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
import numpy.typing as npt

from ....core.components.elements import Element
from ....core.components.interactions import Interaction
from ....core.components.laws import BaseLaw, RateLaw
from ....core.components.laws.utils import reduction
from ....core.engine.backends import BaseBackend
from ....core.engine.solvers import BaseSolver
from ....core.errors import ValidationError
from ....core.systems import BaseSystem, System
from ....core.types import Observable

TOLERANCE = 1e-9


class LinearReplicatorSystem(BaseSystem):
    """The linear replicator flow `dx/dt = W x - (1^T W x) x` of a given matrix.

    The shares approach the Perron eigenvector of the matrix.

    Every type is a member of the group `population`, whose share `x_i` grows by `sum_j W_ij x_j`, the production of
    type `i` from all types, and the mean production `1^T W x` keeps the total of the shares at 1. The flow is linear
    up to the normalisation, so `y' = W y` has the same direction, and for a primitive matrix with nonnegative
    off-diagonal entries the shares approach its Perron eigenvector, normalised to sum 1, at the rate of the gap between
    the real parts of its two largest eigenvalues. A reducible matrix can have several attractors, and the limit then
    depends on the initial shares. With `W = Q diag(f)`, the fitnesses `f` of the types and the mutation matrix `Q`
    whose entry `Q_ij` is the probability that type `j` copies into type `i`, it is Eigen's quasispecies, and with a 0
    or 1 catalytic matrix `M`, nonzero at `(i, j)` when type `j` catalyses type `i`, it is the population dynamics of
    Jain and Krishna on a fixed network, whose surviving types form the autocatalytic sets. The system has the shares
    `population.x` of the types.

    `simulate()` runs to time 100 in frames 0.1 apart by default.

    Args:
        matrix:
            The square matrix `W` of the flow, with nonnegative off-diagonal entries, one row per type, by default the
            two-type quasispecies `((1.0, 0.05), (0.05, 0.9))`.

        x:
            The initial shares of the types, which sum to 1, or `None` for equal shares.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers of the system, or `None` for fresh entropy.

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
        - Eigen 1971
        - Jain and Krishna 1998
        - Gros 2015

    Examples:
        >>> from skcomplex.systems.biology.evolution import LinearReplicatorSystem
        >>> system = LinearReplicatorSystem(matrix=[[1.0, 0.05], [0.05, 0.9]])
        >>> shares = system.prepare().simulate().get_values('population.x')[-1]
        >>> [round(float(share), 3) for share in shares]
        [0.707, 0.293]
    """

    _horizon = np.arange(1001) * 0.1

    _topics = ('quasispecies', 'replicator', 'ode', 'autocatalytic set', 'Perron eigenvalue')

    def __init__(
        self,
        *,
        matrix: npt.ArrayLike = ((1.0, 0.05), (0.05, 0.9)),
        x: Sequence[float] | None = None,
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
        self.matrix = matrix
        self.x = x

    def _check(self) -> None:
        """Raise an error for a matrix that is not square or has a negative off-diagonal entry, or for bad shares.

        Raises:
            ValidationError:
                The matrix is not a square matrix of finite numbers or has a negative off-diagonal entry, or the shares
                have another length than the matrix, a negative entry, or a total other than 1, named in the message.
        """
        super()._check()
        matrix = np.asarray(self.matrix, dtype=float)
        types = len(matrix) if matrix.ndim else 0
        if not types or matrix.shape != (types, types) or not np.isfinite(matrix).all():
            error_msg = (
                f'The matrix of the system LinearReplicatorSystem {self.label!r} must be a square matrix of finite '
                f'numbers, not one of shape {matrix.shape}.'
            )
            raise ValidationError(error_msg)
        if (matrix[~np.eye(len(matrix), dtype=bool)] < 0).any():
            error_msg = (
                f'The matrix of the system LinearReplicatorSystem {self.label!r} must have nonnegative off-diagonal '
                'entries, so the shares stay on the simplex.'
            )
            raise ValidationError(error_msg)
        if self.x is None:
            return
        shares = np.asarray(self.x, dtype=float)
        if shares.shape != (len(matrix),) or (shares < 0).any() or abs(shares.sum() - 1) > TOLERANCE:
            error_msg = (
                f'The shares x of the system LinearReplicatorSystem {self.label!r} must be {len(matrix)} nonnegative '
                f'numbers that sum to 1, not {self.x!r}.'
            )
            raise ValidationError(error_msg)

    def _build_system(self) -> System:
        """Return the system of the linear replicator flow of the matrix."""
        weights = np.asarray(self.matrix, dtype=float)
        types = len(weights)
        shares = [1 / types] * types if self.x is None else [float(share) for share in self.x]
        population = Element('population', values={'x': shares}, n_members=types)

        def get_laws(s: SimpleNamespace) -> list[BaseLaw]:
            """Return the linear growth of the shares, renormalised by the mean production."""
            production = reduction(s.target.x, weights=weights)
            return [RateLaw(s.target.x, production - reduction(production) * s.target.x)]

        flow = Interaction('flow', roles={'target': 'population'}, laws=get_laws)
        return System(self.label, elements=[population], interactions=[flow])
