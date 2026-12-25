"""
# Power-series automaton

The cells sit on a ring of 31 cells and hold formal power series over the rationals, truncated at the order 8. Every
cell becomes `x(n) - t x(n + 1)`, a bijective automaton over the ring `K[[t]]` whose inverse
`sigma(y)(n) = sum_j t^j y(n + j)` is not continuous, so it is no cellular automaton. From the constant series 1 in the
middle cell, the `k`-th cell to the left holds `C(s, k) (-t)^k` after `s` steps.
"""

# %%
# The run starts from the series 1 in the middle cell and logs every coefficient of every cell.

from collections.abc import Callable, Mapping, Sequence
from math import comb
from types import SimpleNamespace
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from shared.checks import check_system
from skcomplex.components.elements import Element
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.components.spaces import BaseSpace, LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, PowerSeries, Role

RATIONAL_SERIES = PowerSeries()
FORWARD = Neighborhood('lattice', {'offsets': ((0,), (1,))})


class PowerSeriesCellElement(Element):
    """Cell of an automaton over a ring `K[[t]]` of truncated formal power series.

    The series are truncated at an order. The cell holds the value `value` in the ring it is given, the coefficients
    `a_0, ..., a_{order - 1}` of a series, which a local rule reads as one row per cell.

    Args:
        label:
            The label of the cell or the cells.

        ring:
            The truncated power series ring of the values.

        value:
            The coefficients of the series, one row per cell, or a number for every coefficient.

        space:
            The space with one cell on every site, such as a lattice, or `None` for one cell.
    """

    def __init__(
        self,
        label: str,
        *,
        ring: PowerSeries = RATIONAL_SERIES,
        value: npt.ArrayLike = 0.0,
        space: BaseSpace | None = None,
    ) -> None:
        super().__init__(label, space=space)
        self.ring = ring
        self.value = value

    def _get_hints(self) -> dict[str, object]:
        """Return the hint of the value, in the ring of the cell.

        The ring describes the value, so it is no value itself.
        """
        return {'value': Annotated[object, self.ring]}


class PowerSeriesDifferenceInteraction(Interaction):
    """Difference `τ(x)(n) = x(n) - t x(n + 1)` of cells holding truncated power series.

    The coefficients of every series sit on the last axis of the state `value`, and the product with `t` shifts them
    by one place in the ring.

    Args:
        label:
            The label of the interaction.

        target:
            The cells whose state `value` the difference changes.

        ring:
            The truncated power series ring of the values.
    """

    def __init__(self, label: str, *, target: Role = 'cells', ring: PowerSeries = RATIONAL_SERIES) -> None:
        super().__init__(label)
        self.target = target
        self.ring = ring

    def _get_function(self) -> Callable[[Array, Array], Array]:
        """Return `x(n) - t x(n + 1)` in the ring, with the coefficients on the last axis."""
        ring = self.ring
        variable = ring.get_coefficients_of(ring.ring.gen())

        def difference(here: Array, right: Array, **kwargs: object) -> Array:
            return ring.reduce(here - ring.multiply(variable, right))

        return difference

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the difference with the cell to the right as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        value = context.target.value
        self.laws_: list[BaseTerm] = [
            DynamicLaw(
                target=value,
                update=self._get_function(),
                update_params={'neighborhood': FORWARD},
                label=self.label,
            ),
        ]


class PowerSeriesAutomatonSystem(BaseSystem):
    """The automaton `τ(x)(n) = x(n) - t x(n + 1)` over the power series `K[[t]]`.

    The power series are formal, on a ring. The alphabet `K[[t]]` has infinite dimension, and the automaton is bijective
    with the inverse `sigma(y)(n) = sum_j t^j y(n + j)`, which is not continuous, so it is no cellular automaton
    (Ceccherini-Silberstein and Coornaert 2023, Exercise 1.37). The cells hold the series truncated at the order, which
    keeps every coefficient below it exact, since the coefficient of `t^i` of the image reads coefficients of `t^i` and
    `t^(i - 1)` alone. From the constant series 1 at one cell, the cells at step `s` hold `C(s, k) (-t)^k` at the `k`-th
    cell to the left, as long as `k` stays below the order. The system has the coefficients `cells.value`.

    Args:
        n_cells:
            The number of cells of the periodic lattice.

        order:
            The number of coefficients kept.

        ring:
            The ring of the coefficients, the field `K`, `'QQ'`, `'RR'`, or `'GF(p)'`.

        initial:
            The initial coefficients, an array of shape `(n_cells, order)`, or `None` for the series 1 in the middle
            cell.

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

    References:
        - Ceccherini-Silberstein and Coornaert 2023
    """

    _topics = ('lattice', 'infinite alphabet', 'power series', 'bijective')

    def __init__(
        self,
        *,
        n_cells: int = 31,
        order: int = 8,
        ring: str = 'QQ',
        initial: npt.ArrayLike | None = None,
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
        self.n_cells = n_cells
        self.order = order
        self.ring = ring
        self.initial = initial

    def _build_system(self) -> System:
        """Return the system of the cells of truncated series and their difference."""
        ring = PowerSeries(self.order, self.ring)
        if self.initial is None:
            values = np.zeros((self.n_cells, self.order))
            values[self.n_cells // 2, 0] = 1.0
        else:
            values = np.asarray(self.initial, dtype=float)
        cells = PowerSeriesCellElement('cells', ring=ring, value=values, space=LatticeSpace(self.n_cells))
        return System(
            self.label,
            elements=[cells],
            interactions=[PowerSeriesDifferenceInteraction('difference', target='cells', ring=ring)],
        )


SYSTEM = 'power_series_automaton'

observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint='default')
trajectory = (
    PowerSeriesAutomatonSystem(n_cells=31, order=8).prepare().simulate(horizon=np.arange(13), observers=[observer])
)

# %%
# Coefficients and the inverse
# ----------------------------
# The coefficient of `t^k` should sit only at the cell `k` to the left of the middle, with the value `C(s, k) (-1)^k`,
# so each power lights one diagonal. Applying the geometric inverse `sum_j t^j y(n + j)` to the last configuration
# should give back the configuration one step earlier, exactly, since the truncation keeps every coefficient below the
# order.

values = trajectory.get_values('cells.value')
steps = values.shape[0] - 1
last, before = values[-1], values[-2]
recovered = np.zeros_like(last)
for shift in range(last.shape[1]):
    recovered[:, shift:] += np.roll(last, -shift, axis=0)[:, : last.shape[1] - shift]
fig, (image, check) = plt.subplots(1, 2, figsize=(10, 4))
shown = image.imshow(np.sign(last.T) * np.log10(1 + np.abs(last.T)), aspect='auto', cmap='coolwarm')
image.set_xlabel('cell n')
image.set_ylabel('power of t')
image.set_title(f'Signed log of the coefficients at step {steps}')
fig.colorbar(shown, ax=image)
middle = 15
powers = np.arange(last.shape[1])
check.semilogy(powers, np.abs(last[middle - powers, powers]), 'o', label='coefficient of $t^k$ at cell $-k$')
check.semilogy(
    powers,
    [np.prod(np.arange(steps - k + 1, steps + 1)) / np.prod(np.arange(1, k + 1)) for k in powers],
    '--',
    color='black',
    label='$C(s, k)$',
)
check.set_xlabel('k')
check.set_title(f'Inverse recovers the previous step: {np.array_equal(recovered, before)}')
check.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, the series 1 spreads binomial coefficients, the geometric
# series inverts the automaton, and over a prime field every coefficient stays a residue.


def _run(system, until):
    """Return the trajectory of a system run for whole steps up to `until`, seeded with 0 when its seed is unset."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=0)
    return system.prepare().simulate(horizon=np.arange(0.0, until + 0.5, 1))


check_system(PowerSeriesAutomatonSystem(n_cells=31, order=8))
steps, order = 5, 8
values = _run(PowerSeriesAutomatonSystem(n_cells=21, order=order), steps).get_values('cells.value')[-1]
middle = 10
for k in range(steps + 1):
    expected = np.zeros(order)
    expected[k] = comb(steps, k) * (-1) ** k
    np.testing.assert_array_equal(values[middle - k], expected)

rng = np.random.default_rng(0)
order, size = 5, 9
initial = rng.integers(-2, 3, (size, order)).astype(float)
image = _run(PowerSeriesAutomatonSystem(n_cells=size, order=order, initial=initial), 1).get_values('cells.value')[-1]
recovered = np.zeros_like(image)
for shift in range(order):
    recovered[:, shift:] += np.roll(image, -shift, axis=0)[:, : order - shift]
np.testing.assert_array_equal(recovered, initial)

values = _run(PowerSeriesAutomatonSystem(n_cells=15, order=6, ring='GF(3)'), 10).get_values('cells.value')
assert set(np.unique(values)) <= {0.0, 1.0, 2.0}
