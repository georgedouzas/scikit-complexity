"""
# Linear replicator flow

The shares of a population of types grow with a matrix `W`, `dx/dt = W x - (1^T W x) x`, and the mean production
keeps them on the simplex. Up to the normalisation the flow is linear, so the shares approach the Perron eigenvector
of `W`: the quasispecies of a mutation-selection matrix, or the autocatalytic set of a catalytic network.
"""

# %%
# The example builds `LinearReplicatorSystem` with the two-type quasispecies matrix `((1.0, 0.05), (0.05, 0.9))`: the
# first type replicates faster, and both mutate into each other at rate 0.05. The observer saves every tenth frame
# with the default blueprint, whose primary view is the time series of the shares.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from shared.checks import check_system, expect_error
from skcomplex.core.components.elements import Element
from skcomplex.core.components.interactions import Interaction
from skcomplex.core.components.laws import BaseLaw, RateLaw
from skcomplex.core.components.laws.utils import reduction
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver, ScipyODESolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.errors import ValidationError
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable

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
    """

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


SYSTEM = 'linear_replicator'


def perron(matrix: np.ndarray) -> np.ndarray:
    """Return the Perron eigenvector of a matrix, normalised to sum 1."""
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    vector = np.abs(np.real(eigenvectors[:, np.argmax(np.real(eigenvalues))]))
    return vector / vector.sum()


quasispecies = np.array([[1.0, 0.05], [0.05, 0.9]])
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=10)
trajectory = (
    LinearReplicatorSystem(matrix=quasispecies, x=[0.05, 0.95])
    .prepare()
    .simulate(horizon=np.arange(1001) * 0.1, observers=[observer])
)

# %%
# The quasispecies
# ----------------
# Mutation keeps the slower type alive, so selection does not remove it. Started from few of the fast type, the
# shares should converge to the Perron eigenvector of `W`, about `(0.707, 0.293)`.

fig, ax = plt.subplots(figsize=(7, 4))
shares = trajectory.get_values('population.x')
for index, color in enumerate(['tab:blue', 'tab:orange']):
    ax.plot(trajectory.times, shares[:, index], color=color, label=f'type {index}')
    ax.axhline(perron(quasispecies)[index], color=color, linestyle='--')
ax.set_xlabel('time')
ax.set_ylabel('share')
ax.set_title('The shares converge to the Perron eigenvector (dashed)')
ax.legend()
plt.show()

# %%
# The attractor of a catalytic network
# ------------------------------------
# With a 0 or 1 catalytic matrix `M`, nonzero at `(i, j)` when species `j` catalyses species `i`, the flow is the
# population dynamics of Jain and Krishna on a fixed network. Species 0 and 1 catalyse each other, a two-cycle, species
# 1 catalyses species 2, and species 3 has no catalyst. The cycle and the species it feeds form the autocatalytic set,
# so species 3 should die out and the others should reach the Perron eigenvector `(1/3, 1/3, 1/3, 0)`.

catalysis = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=float)
trajectory = LinearReplicatorSystem(matrix=catalysis).prepare().simulate(horizon=np.arange(301) * 0.1)
shares = trajectory.get_values('population.x')
fig, ax = plt.subplots(figsize=(7, 4))
for index in range(4):
    ax.plot(trajectory.times, shares[:, index], label=f'species {index}')
ax.scatter(np.full(4, trajectory.times[-1]), perron(catalysis), color='black', zorder=3, label='Perron eigenvector')
ax.set_xlabel('time')
ax.set_ylabel('share')
ax.set_title('The autocatalytic set takes the population')
ax.legend()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must; the shares approach the Perron vector of the matrix, and a
# matrix that is not square or Metzler, or shares off the simplex, are rejected.


def _frames(until, dt):
    """Return the frame times from 0 to `until` every `dt`, the last frame being `until` itself."""
    steps = math.ceil(until / dt - 1e-9)
    return np.minimum(np.arange(steps + 1) * float(dt), until)


def _run_until(system, until, dt=None, solver=None, random_state=None):
    """Return the trajectory of a system run until a time, with a solver and a seed it does not hold, if given."""
    if solver is not None:
        system.set_params(solver=solver)
    params = system.get_params(deep=False)
    if random_state is not None and 'random_state' in params and params['random_state'] is None:
        system = system.set_params(random_state=random_state)
    return system.prepare().simulate(until if dt is None else _frames(until, dt))


PRECISE = ScipyODESolver(method='DOP853', rtol=1e-12, atol=1e-14)


def _perron(matrix):
    """Return the Perron eigenvector of a matrix, normalised to sum 1."""
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    vector = np.abs(np.real(eigenvectors[:, np.argmax(np.real(eigenvalues))]))
    return vector / vector.sum()


check_system(LinearReplicatorSystem(matrix=quasispecies, x=[0.05, 0.95]))
matrix = np.array([[1.0, 0.05], [0.05, 0.9]])
shares = _run_until(LinearReplicatorSystem(matrix=matrix), 100, dt=1.0, solver=PRECISE).get_values('population.x')
assert np.abs(shares[-1] - _perron(matrix)).max() < 1e-4
assert np.abs(shares.sum(axis=1) - 1).max() < 1e-8

matrix = np.array([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
shares = _run_until(LinearReplicatorSystem(matrix=matrix), 100, dt=1.0, solver=PRECISE).get_values('population.x')[-1]
assert shares[3] < 1e-6
assert np.abs(shares - _perron(matrix)).max() < 1e-4
assert np.abs(shares - [1 / 3, 1 / 3, 1 / 3, 0.0]).max() <= 1e-4

first = _run_until(LinearReplicatorSystem(matrix=np.eye(2), x=[0.25, 0.75]), 1, dt=1.0).get_values('population.x')[0]
assert np.abs(first - [0.25, 0.75]).max() <= 1e-6

for params, name in [
    ({'matrix': [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]}, 'matrix'),
    ({'matrix': [[1.0, -0.1], [0.1, 1.0]]}, 'matrix'),
    ({'matrix': np.eye(2), 'x': [0.2, 0.3, 0.5]}, 'x'),
    ({'matrix': np.eye(2), 'x': [1.2, -0.2]}, 'x'),
    ({'matrix': np.eye(2), 'x': [0.2, 0.3]}, 'x'),
]:
    with expect_error(ValidationError, f'LinearReplicatorSystem.*{name}|{name}.*LinearReplicatorSystem'):
        LinearReplicatorSystem(**params).prepare()

LinearReplicatorSystem(matrix=[[-0.5, 1.0], [1.0, 0.2]]).prepare()
