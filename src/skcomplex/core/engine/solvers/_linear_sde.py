"""Sample linear stochastic differential equations exactly."""

# Author: Georgios Douzas <gdouzas@icloud.com>
# License: MIT

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import scipy.linalg
import scipy.sparse
from scipy.sparse.csgraph import connected_components

from ..._tags import SolverTags, Tags
from ...errors import SolverError, ValidationError
from ...types import Array
from ..problems import Problem, RunState
from ._solver import Solver

PROBES = 3
TOLERANCE = 1e-9


@dataclass(frozen=True)
class _LinearBlocks:
    """The stacked uncoupled blocks of one size of a linear SDE.

    The SDE is `dx = (A x + c) dt + B dW`.

    Args:
        indices:
            The state indices of every block, one row per block.

        drift:
            The matrices `A` of the blocks.

        offset:
            The constant parts `c` of the drifts of the blocks.

        covariance:
            The rates `B C B^T` at which the noise of every block adds covariance, with the correlation `C` of the
            processes.
    """

    indices: npt.NDArray[np.intp]
    drift: Array
    offset: Array
    covariance: Array


@dataclass(frozen=True)
class _BlockTransition:
    """The exact Gaussian transition of stacked blocks over one step.

    Args:
        indices:
            The state indices of every block, one row per block.

        propagator:
            The matrices `e^(A h)` of the blocks.

        shift:
            The means `integral_0^h e^(A s) ds c` of the blocks started at zero.

        factor:
            The factors `F` with `F F^T` the covariance of every block after the step, or `None` without noise.
    """

    indices: npt.NDArray[np.intp]
    propagator: Array
    shift: Array
    factor: Array | None


class ExactLinearSDESolver(Solver):
    """A solver that samples linear stochastic differential equations exactly.

    For a problem whose drift is affine in the state, `dx = (A x + c) dt + B dW`, with constant `A`, `c`, and noise
    amplitudes `B`, the state after a step `h` is Gaussian with the mean `e^(A h) x + integral_0^h e^(A s) ds c` and
    the covariance `integral_0^h e^(A s) B C B^T e^(A^T s) ds`, where `C` is the correlation of the Wiener processes,
    so shared and correlated noise enter it. The solver draws every frame interval in one step from this law, so the
    recorded states carry no discretisation error whatever the time between frames. For the Ornstein-Uhlenbeck process
    `dx = -k x dt + sqrt(2 D) dW` it sets `x' = a x + sqrt(s2) xi` with `a = e^(-k h)` and `s2 = D (1 - a^2) / k`.
    It reads `A` from the exact Jacobian of the problem, or by differences of unit steps, and checks the drift and the
    noise at seeded probe states and times of the first step. A drift that is not affine in the state, a coefficient
    that depends on time, or a noise amplitude that depends on the state raises `SolverError`, which names the first
    state that differs and suggests `SDESolver`. Events, jumps, boundaries, delays, and renewals are outside its tags.
    The matrix exponentials, by `scipy.linalg.expm` of the augmented matrix and by the block exponential of Van Loan,
    are computed once per step length for every set of coupled states, so it suits problems whose coupled sets hold up
    to a few thousand states. Its draws come from the random stream of the run, so a seed gives the same run, but they
    differ from the draws of `SDESolver`. It is chosen explicitly, as `solver=ExactLinearSDESolver()` or
    `solver='exact_linear_sde'`. It samples velocities of particles in a fluid, the noisy relaxation of a climate
    variable, and the fluctuations of an interest rate.

    Read more in the user guide, under Solvers.

    See Also:
        SDESolver: Steps stochastic differential equations of any drift with fixed steps.
        RungeKuttaSolver: Steps rates without noise.

    Examples:
        >>> from skcomplex.core.engine.solvers import ExactLinearSDESolver
        >>> from skcomplex.systems.mathematics.stochastic_processes import OrnsteinUhlenbeckSystem
        >>> system = OrnsteinUhlenbeckSystem(n_particles=4000, solver=ExactLinearSDESolver())
        >>> values = system.set_params(random_state=0).prepare().simulate(horizon=[0.0, 1.0]).get_values('particles.x')
        >>> bool(abs(values[-1].var() - 0.25 * (1 - 0.1353)) < 0.02)
        True
    """

    def _get_tags(self) -> Tags:
        """Return the tags of what the solver runs and how it steps."""
        return Tags(
            'solver',
            solver_tags=SolverTags(
                'stochastic differential equations',
                other_forms=frozenset({'ordinary differential equations'}),
                time=frozenset({'continuous'}),
                law_forms=frozenset({'noise', 'rate'}),
                noise=frozenset({'correlated', 'diagonal', 'shared'}),
                orders=frozenset({'integer'}),
            ),
        )

    def _prepare(self, context: Problem | None) -> None:
        """Prepare the solver for a problem and forget the transitions of earlier problems.

        Args:
            context:
                The compiled problem.
        """
        super()._prepare(context)
        self.blocks_: dict[bytes, list[_LinearBlocks]] = {}
        self.transitions_: dict[tuple[bytes, float], list[_BlockTransition]] = {}

    def _get_exact_matrix(self, t: float, x: Array, p: Array) -> scipy.sparse.csr_array | None:
        """Return the exact Jacobian of the drift, or `None` when the problem derives none."""
        jacobian = self.problem_.jacobian
        if jacobian is None:
            return None
        try:
            jacobian.prepare(self.problem_)
        except ValidationError:
            return None
        return scipy.sparse.csr_array(jacobian.apply(RunState(t, x, p)).values_)

    def _get_matrix(self, t: float, x: Array, p: Array) -> scipy.sparse.csr_array:
        """Return the matrix `A` of the drift, exact or by differences of unit steps.

        Differences are exact for an affine drift, which the probes check after, so one step per state suffices.
        """
        exact = self._get_exact_matrix(t, x, p)
        if exact is not None:
            return exact
        drift = self._get_drift()
        start = drift(t, x, p)
        rows: list[npt.NDArray[np.intp]] = []
        columns: list[npt.NDArray[np.intp]] = []
        values: list[Array] = []
        for column in range(x.size):
            ahead = x.copy()
            ahead[column] += 1.0
            change = drift(t, ahead, p) - start
            found = np.flatnonzero(change)
            rows.append(found)
            columns.append(np.full(found.size, column))
            values.append(change[found])
        size = (x.size, x.size)
        return scipy.sparse.csr_array((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))), size)

    def _get_noise(self, t: float, x: Array, p: Array) -> scipy.sparse.csr_array:
        """Return the noise matrix `B L` with the factors `L` of correlated processes."""
        problem = self.problem_
        size = (x.size, problem.n_processes)
        if problem.diffusion is None or not problem.n_processes:
            return scipy.sparse.csr_array(size)
        amplitudes = problem.diffusion(t, x, p)
        noise = scipy.sparse.csr_array((amplitudes, (problem.noise_rows, problem.noise_columns)), size)
        mixing = scipy.sparse.lil_array(scipy.sparse.eye_array(problem.n_processes))
        for block in problem.noise_blocks:
            mixing[block.start : block.start + block.size, block.start : block.start + block.size] = block.factor
        return scipy.sparse.csr_array(noise @ scipy.sparse.csr_array(mixing))

    def _raise_mismatch(self, residual: Array, scale: Array, rows: npt.NDArray[np.intp], what: str) -> None:
        """Raise an error naming the first state whose residual exceeds the tolerance."""
        failed = np.flatnonzero(~(np.abs(residual) <= TOLERANCE * scale))
        if not failed.size:
            return
        name = self.problem_.states.component_names[int(rows[failed[0]])]
        error_msg = (
            f'{type(self).__name__} samples linear SDEs exactly, but {what} of {name} is not. Use SDESolver, which '
            'steps any drift and noise.'
        )
        raise SolverError(error_msg)

    def _check_affine(self, t: float, until: float, x: Array, p: Array, matrix: scipy.sparse.csr_array) -> None:
        """Raise an error when the drift is not affine or the noise is not constant.

        The drift must be `A x + c` and the noise amplitudes constant at seeded probe states and times.

        Args:
            t:
                The start time of the first step.

            until:
                The end time of the first step, which bounds the probe times.

            x:
                The state at the start, around which the probe states lie.

            p:
                The parameter vector.

            matrix:
                The matrix `A` of the drift.

        Raises:
            SolverError:
                The drift is not affine in the state with constant coefficients, or a noise amplitude changes.
        """
        problem, drift = self.problem_, self._get_drift()
        rng = np.random.default_rng(0)
        offset = drift(t, np.zeros_like(x), p)
        amplitudes = None if problem.diffusion is None else problem.diffusion(t, x, p)
        times = t + (until - t) * rng.uniform(0.0, 1.0, PROBES)
        states = x + np.maximum(np.abs(x), 1.0) * rng.standard_normal((PROBES, x.size))
        rows = np.arange(x.size)
        for time, state in zip(times, states, strict=True):
            linear = matrix @ state
            scale = abs(matrix) @ np.abs(state) + np.abs(offset) + 1.0
            self._raise_mismatch(drift(time, state, p) - linear - offset, scale, rows, 'the drift')
            if amplitudes is None or problem.diffusion is None:
                continue
            changed = problem.diffusion(time, state, p) - amplitudes
            self._raise_mismatch(changed, np.abs(amplitudes) + 1.0, problem.noise_rows, 'the noise amplitude')

    @staticmethod
    def _get_stacked(
        matrix: scipy.sparse.csr_array,
        labels: npt.NDArray[np.intp],
        slot: npt.NDArray[np.intp],
        position: npt.NDArray[np.intp],
        shape: tuple[int, ...],
    ) -> Array:
        """Return the dense blocks of a sparse matrix for the coupled sets of one size.

        There is one block per set. A set lies at `slot` of its label, and a state at its `position` within its set.
        """
        count, size = shape
        stacked = np.zeros((count, size, size))
        entries = scipy.sparse.coo_array(matrix)
        entries.sum_duplicates()
        inside = slot[labels[entries.row]] >= 0
        rows, columns = entries.row[inside], entries.col[inside]
        stacked[slot[labels[rows]], position[rows], position[columns]] = entries.data[inside]
        return stacked

    def _get_blocks(self, t: float, until: float, x: Array, p: Array) -> list[_LinearBlocks]:
        """Return the uncoupled blocks of the linear SDE, grouped by size.

        It checks first that the SDE is linear.
        """
        key = p.tobytes()
        if key in self.blocks_:
            return self.blocks_[key]
        matrix = self._get_matrix(t, x, p)
        self._check_affine(t, until, x, p, matrix)
        offset = self._get_drift()(t, np.zeros_like(x), p)
        noise = self._get_noise(t, x, p)
        covariance = scipy.sparse.csr_array(noise @ noise.T)
        links = abs(matrix) + abs(matrix.T) + abs(covariance)
        _, labels = connected_components(links, directed=False)
        sizes = np.bincount(labels)
        order = np.argsort(labels, kind='stable')
        position = np.empty(x.size, dtype=np.intp)
        position[order] = np.arange(x.size) - (np.cumsum(sizes) - sizes)[labels[order]]
        blocks = []
        for size in np.unique(sizes):
            slot = np.full(sizes.size, -1)
            slot[sizes == size] = np.arange(np.count_nonzero(sizes == size))
            inside = np.flatnonzero(slot[labels] >= 0)
            indices = np.empty((np.count_nonzero(sizes == size), int(size)), dtype=np.intp)
            indices[slot[labels[inside]], position[inside]] = inside
            blocks.append(
                _LinearBlocks(
                    indices,
                    self._get_stacked(matrix, labels, slot, position, indices.shape),
                    offset[indices],
                    self._get_stacked(covariance, labels, slot, position, indices.shape),
                ),
            )
        self.blocks_[key] = blocks
        return blocks

    @staticmethod
    def _get_transition(blocks: _LinearBlocks, step: float) -> _BlockTransition:
        """Return the exact transition of stacked blocks over one step.

        Blocks of equal coefficients share one computation. The mean comes from the exponential of the augmented matrix
        `[[A, c], [0, 0]] h`, and the covariance from the block exponential `[[-A, Q], [0, A^T]] h` of Van Loan, as
        `F22^T F12`, factored by `eigh` with negative rounding clipped to 0.
        """
        count, size = blocks.indices.shape
        rows = np.concatenate(
            [blocks.drift.reshape(count, -1), blocks.offset, blocks.covariance.reshape(count, -1)],
            axis=1,
        )
        unique, inverse = np.unique(rows, axis=0, return_inverse=True)
        drift = unique[:, : size * size].reshape(-1, size, size)
        offset = unique[:, size * size : size * size + size]
        covariance = unique[:, size * size + size :].reshape(-1, size, size)
        augmented = np.zeros((len(unique), size + 1, size + 1))
        augmented[:, :size, :size], augmented[:, :size, size] = drift, offset
        exponential = scipy.linalg.expm(augmented * step)
        propagator, shift = exponential[:, :size, :size], exponential[:, :size, size]
        factor = None
        if np.any(covariance):
            loan = np.zeros((len(unique), 2 * size, 2 * size))
            loan[:, :size, :size], loan[:, :size, size:] = -drift, covariance
            loan[:, size:, size:] = np.swapaxes(drift, 1, 2)
            blocked = scipy.linalg.expm(loan * step)
            spread = np.swapaxes(blocked[:, size:, size:], 1, 2) @ blocked[:, :size, size:]
            values, vectors = np.linalg.eigh((spread + np.swapaxes(spread, 1, 2)) / 2)
            factor = (vectors * np.sqrt(np.clip(values, 0.0, None))[:, np.newaxis, :])[inverse.ravel()]
        return _BlockTransition(blocks.indices, propagator[inverse.ravel()], shift[inverse.ravel()], factor)

    def _advance(self, t: float, x: Array, p: Array, until: float) -> Array:
        """Draw the state at `until` from the exact Gaussian transition, in one step.

        Args:
            t:
                The current time.

            x:
                The current state vector.

            p:
                The parameter vector.

            until:
                The time to advance to.

        Returns:
            state:
                The state vector at time `until`.

        Raises:
            SolverError:
                The drift is not affine in the state with constant coefficients, or a noise amplitude changes.
        """
        if until <= t or self.problem_.drift is None:
            return x
        step = until - t
        key = (p.tobytes(), step)
        if key not in self.transitions_:
            blocks = self._get_blocks(t, until, x, p)
            self.transitions_[key] = [self._get_transition(stacked, step) for stacked in blocks]
        state = x.copy()
        for transition in self.transitions_[key]:
            values = x[transition.indices]
            mean = np.einsum('bij,bj->bi', transition.propagator, values) + transition.shift
            if transition.factor is not None:
                draws = self.random_state_.standard_normal(values.shape)
                mean += np.einsum('bij,bj->bi', transition.factor, draws)
            state[transition.indices] = mean
        return state
