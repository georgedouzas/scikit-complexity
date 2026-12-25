"""
# Even and S-gap subshifts

The cells are a window of 120 cells of a binary configuration whose runs of zeros between consecutive ones have even
lengths, the even subshift, the S-gap subshift for the even numbers. The configuration is drawn from the measure of
maximal entropy, whose gaps are independent with the probability `φ^-(h + 1)` for the golden ratio `φ`, and every step
shifts the window by one cell, with the cell that enters drawn from the gap since the last one.
"""

# %%
# The space-time image shows the window at every eighth step, the configuration sliding to the left.

import math
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import scipy.optimize

from shared.checks import check_system, expect_error
from shared.computer_science.automata import BinaryCellElement
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.errors import ParameterError
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role, check_random_state

OUTSIDE = -1.0
GAP_CAP = 10
BURN_IN = 3


class GapShiftInteraction(Interaction):
    """Shift of a window of a binary configuration whose gaps between ones are independent.

    Every step moves the window one cell to the left. The cell entering on the right is a one with the hazard of the
    gap since the last one, the probability that a gap of that length ends there.

    Args:
        label:
            The label of the interaction.

        target:
            The cells of the window, whose state `alive` the shift moves.

        hazards:
            The probability that a gap ends at every length, from 0.

        n_cells:
            The number of cells of the window.
    """

    def __init__(
        self,
        label: str,
        *,
        target: Role = 'cells',
        hazards: Sequence[float] = (1.0,),
        n_cells: int = 120,
    ) -> None:
        super().__init__(label)
        self.target = target
        self.hazards = hazards
        self.n_cells = n_cells

    def _get_function(self) -> Callable[..., Array]:
        """Return the shift that reads the cell to the right, or draws a new cell at the right end."""
        hazards = np.asarray(self.hazards, dtype=float)

        def shift(*values: Array, random: Array, **kwargs: object) -> Array:
            window = np.stack(values)
            right, inside = window[-1], window[1:-1]
            ones = inside[::-1] == 1
            gap = np.where(ones.any(axis=0), ones.argmax(axis=0), inside.shape[0])
            drawn = (random < hazards[np.minimum(gap, hazards.size - 1)]).astype(float)
            return np.where(right == OUTSIDE, drawn, right)

        return shift

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the shift, which reads the whole window and the cell to the right, as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        window = Neighborhood('lattice', {'offsets': tuple((offset,) for offset in range(1 - self.n_cells, 2))})
        alive = context.target.alive
        self.laws_: list[BaseTerm] = [
            DynamicLaw(
                target=alive,
                update=self._get_function(),
                update_params={'neighborhood': window, 'stochastic': True},
                label=self.label,
            ),
        ]


class GapSubshiftSystem(BaseSystem):
    """The shift on the S-gap subshift.

    The S-gap subshift holds the binary sequences whose runs of zeros between ones lie in `S`.

    With `S` the even numbers it is the even subshift, strictly sofic and not of finite type (Ceccherini-Silberstein and
    Coornaert 2023, Exercises 1.85 and 1.92). The cells are a window of a configuration drawn from the measure of
    maximal entropy, whose gaps are independent with the probability `λ^-(h + 1)` of the gap `h`, where `λ` solves
    `sum_(h in S) λ^-(h + 1) = 1` and `log λ` is the entropy. Every step shifts the window one cell to the left, and the
    cell entering on the right is a one with the probability that the gap since the last one ends there. A gap longer
    than the window counts as the window. Gaps are taken below ten times `n_cells`. The system has the cells
    `cells.alive`.

    Args:
        n_cells:
            The number of cells of the window.

        gaps:
            The allowed numbers of zeros between consecutive ones, the set `S`, or `None` for the even numbers.

        label:
            The label of the system, which names it when it is nested in another one.

        random_state:
            The seed or the generator of the random numbers, or `None` for fresh entropy.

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

    Raises:
        ParameterError:
            No allowed gap lies below ten times `n_cells`.

    References:
        - Ceccherini-Silberstein and Coornaert 2023
    """

    _topics = ('subshift', 'S-gap', 'even shift', 'renewal', 'sofic')

    def __init__(
        self,
        *,
        n_cells: int = 120,
        gaps: Sequence[int] | None = None,
        label: str = 'system',
        random_state: int | np.random.Generator | None = None,
        observables: Sequence[Observable] = (Observable('density', group='cells', variable='alive'),),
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
        self.n_cells = n_cells
        self.gaps = gaps

    @staticmethod
    def _get_gap_lengths(size: int, gaps: Sequence[int] | None) -> npt.NDArray[np.bool_]:
        """Return whether every gap length below the cap is allowed.

        By default the even lengths are allowed.
        """
        lengths = np.arange(GAP_CAP * size)
        if gaps is None:
            return lengths % 2 == 0
        allowed = np.zeros(lengths.size, dtype=bool)
        chosen = np.asarray([gap for gap in gaps if 0 <= gap < lengths.size], dtype=np.intp)
        allowed[chosen] = True
        if not allowed.any():
            error_msg = f'The S-gap subshift needs at least one allowed gap below {lengths.size}, but got {gaps!r}.'
            raise ParameterError(error_msg)
        return allowed

    @staticmethod
    def _get_gap_law(allowed: npt.NDArray[np.bool_]) -> tuple[float, Array, Array]:
        """Return the growth and the gap law of the maximal entropy measure.

        The law is given by the growth `λ`, the gap probabilities `λ^-(h + 1)`, and the hazards.
        """
        lengths = np.flatnonzero(allowed)

        def excess(growth: float) -> float:
            return float(np.sum(growth ** -(lengths + 1.0))) - 1.0

        growth = 1.0 if excess(1.0) <= 0 else float(scipy.optimize.brentq(excess, 1.0, 2.0))
        probabilities = np.where(allowed, growth ** -(np.arange(allowed.size) + 1.0), 0.0)
        probabilities /= probabilities.sum()
        survival = probabilities[::-1].cumsum()[::-1]
        hazards = np.divide(probabilities, survival, out=np.ones_like(probabilities), where=survival > 0)
        return growth, probabilities, hazards

    @staticmethod
    def _get_renewal_cells(size: int, probabilities: Array, random_state: int | np.random.Generator | None) -> Array:
        """Return a window of a configuration whose gaps between ones are independent.

        The gaps are drawn independently, after a burn-in.
        """
        generator = check_random_state(random_state)
        cells: list[float] = []
        while len(cells) < BURN_IN * size:
            cells += [1.0] + [0.0] * int(generator.choice(probabilities.size, p=probabilities))
        return np.asarray(cells[-size:])

    def _build_system(self) -> System:
        """Return the system of a window drawn from the maximal entropy measure and its shift."""
        _, probabilities, hazards = self._get_gap_law(self._get_gap_lengths(self.n_cells, self.gaps))
        cells = self._get_renewal_cells(self.n_cells, probabilities, self.random_state)
        space = LatticeSpace(self.n_cells, boundary='fixed', fill=OUTSIDE)
        shift = GapShiftInteraction('shift', target='cells', hazards=tuple(hazards.tolist()), n_cells=self.n_cells)
        return System(
            self.label,
            elements=[BinaryCellElement('cells', alive=cells, space=space)],
            interactions=[shift],
        )


SYSTEM = 'gap_subshift'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default', interval=8)
trajectory = (
    GapSubshiftSystem(n_cells=120, random_state=0)
    .set_params(random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=2000)
)

# %%
# Gaps and entropy
# ----------------
# Every gap between consecutive ones should be even, and the gaps should follow `φ^-(h + 1)`, so their histogram falls
# by `φ^2` per allowed length. The entropy of the even subshift is `log φ`, and the gap set `{1, 4}` gives another
# S-gap subshift whose gaps take only those lengths.

alive = trajectory.get_values('cells.alive')
stream = np.concatenate([alive[0], alive[1:, -1]])
ones = np.flatnonzero(stream)
gaps = np.diff(ones) - 1
golden = (1 + 5**0.5) / 2
lengths = np.arange(0, 12, 2)
other = GapSubshiftSystem(n_cells=120, gaps=(1, 4), random_state=0)
other_alive = other.set_params(random_state=0).prepare().simulate(horizon=500).get_values('cells.alive')
other_ones = np.flatnonzero(np.concatenate([other_alive[0], other_alive[1:, -1]]))
fig, (histogram, other_ax) = plt.subplots(1, 2, figsize=(10, 4))
histogram.bar(*np.unique(gaps, return_counts=True), label='gaps of the stream')
histogram.plot(lengths, gaps.size * golden ** -(lengths + 1.0), 'o--', color='black', label=r'$\varphi^{-(h + 1)}$')
histogram.set_yscale('log')
histogram.set_xlabel('gap h')
histogram.set_title(f'Even subshift, odd gaps: {int((gaps % 2).sum())}, entropy log φ = {np.log(golden):.3f}')
histogram.legend()
other_ax.bar(*np.unique(np.diff(other_ones) - 1, return_counts=True))
other_ax.set_xlabel('gap h')
other_ax.set_title('S-gap subshift for S = {1, 4}')
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, every window keeps its gaps in the set and moves one cell to
# the left per step, the even subshift has the density of its maximal entropy measure, and an empty set is rejected.

GOLDEN_RATIO = (1 + 5**0.5) / 2


def _run(system, until):
    """Return the trajectory of a system run for whole steps up to `until`, seeded with 0 when its seed is unset."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(horizon=np.arange(0.0, until + 0.5, 1))


def _gaps(cells):
    """Return the runs of zeros between consecutive ones of a window."""
    text = ''.join(str(int(cell)) for cell in cells).strip('0')
    return [len(run) for run in text.split('1')[1:-1]] if text else []


check_system(GapSubshiftSystem(n_cells=120, random_state=0))
for gaps in (None, (1, 4), (0, 3, 5)):
    values = _run(GapSubshiftSystem(n_cells=80, gaps=gaps, random_state=0), 120).get_values('cells.alive')
    allowed = (lambda gap: gap % 2 == 0) if gaps is None else (lambda gap, gaps=gaps: gap in gaps)
    for cells in values:
        assert all(allowed(gap) for gap in _gaps(cells))
values = _run(GapSubshiftSystem(n_cells=60, random_state=0), 5).get_values('cells.alive')
np.testing.assert_array_equal(values[1:, :-1], values[:-1, 1:])
values = _run(GapSubshiftSystem(n_cells=200, random_state=0), 2000).get_values('cells.alive')
lengths = np.arange(0, 400, 2)
mean = np.sum((lengths + 1) * GOLDEN_RATIO ** -(lengths + 1.0))
assert math.isclose(values.mean(), 1 / mean, abs_tol=0.02)
with expect_error(ParameterError, 'at least one allowed gap'):
    GapSubshiftSystem(n_cells=10, gaps=(1000,), random_state=0).prepare()
