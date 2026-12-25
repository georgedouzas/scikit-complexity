"""
# Automaton over an unbounded alphabet

Each cell adds its left neighbour's value to its own, so from a single 1 the line writes out Pascal's triangle: after
`t` steps the cells hold the binomial coefficients `C(t, k)`, whose largest values grow as `2^t`, so no finite alphabet
can hold the states.
"""

# %%
# The ring has 101 cells and the rule runs for 50 steps from a single 1. The system's space-time view shows the raw
# values, in which the last rows outshine all others. After the run the same space-time diagram is logged once more on a
# logarithmic colour scale, and the blueprint puts it first, as the primary view. Since every value only moves right,
# the logarithmic view draws the cells the rule reaches, `C(t, k)` for `k <= t`, with row `t` shifted left by half a
# cell per step, so the rows stack into the familiar symmetric Pascal triangle.

import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from scipy.special import comb

from shared.checks import check_system
from shared.computer_science.automata import PascalCellElement
from skcomplex.components.interactions import Interaction
from skcomplex.components.laws import BaseTerm, DynamicLaw
from skcomplex.components.spaces import LatticeSpace, Neighborhood
from skcomplex.engine.backends import BaseBackend
from skcomplex.engine.solvers import BaseSolver
from skcomplex.engine.viz import RerunObserver
from skcomplex.systems import BaseSystem, System
from skcomplex.types import Array, Observable, Role

PREDECESSORS = Neighborhood('lattice', {'offsets': ((-1,), (0,))})


class AdditiveRuleInteraction(Interaction):
    """Additive rule over the nonnegative integers, `x'(n) = x(n - 1) + x(n)`.

    From a single 1 the cells after `t` steps hold the binomial coefficients `C(t, k)`.

    Args:
        label:
            The label of the interaction.

        target:
            The cells whose state `value` the rule updates.
    """

    def __init__(self, label: str, *, target: Role = 'cells') -> None:
        super().__init__(label)
        self.target = target

    @staticmethod
    def _add(left: Array, center: Array, **kwargs: object) -> Array:
        """Return the sum of a cell and its left neighbour."""
        return left + center

    def _prepare(self, context: SimpleNamespace) -> None:
        """Set the sum with the left neighbour as the law.

        Args:
            context:
                The namespace of the elements a binding of the roles names.
        """
        super()._prepare(context)
        value = context.target.value
        self.laws_: list[BaseTerm] = [
            DynamicLaw(target=value, update=self._add, update_params={'neighborhood': PREDECESSORS}, label=self.label),
        ]


class UnboundedAlphabetAutomatonSystem(BaseSystem):
    """An additive automaton over the nonnegative integers, `x'(n) = x(n - 1) + x(n)`.

    It starts from a single 1.

    Its alphabet has no bound: from a single 1 the cells after `t` steps hold the binomial coefficients `C(t, k)`, so
    every row of Pascal's triangle appears. Reduced modulo 2, the rule is the mirror image of the additive automaton
    `x(n) + x(n + 1)` of Ceccherini-Silberstein and Coornaert (2023, Example 3.3.8), which this system lifts to the
    nonnegative integers. The system has the cells `cells.value`.

    Args:
        n_cells:
            The number of cells of the ring.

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

    _topics = ('lattice', 'integers', 'additive', 'pascal triangle')

    def __init__(
        self,
        *,
        n_cells: int = 101,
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

    def _build_system(self) -> System:
        """Return the system of the cells, a single 1, and their additive rule."""
        value = np.zeros(self.n_cells)
        value[self.n_cells // 2] = 1.0
        return System(
            self.label,
            elements=[PascalCellElement('cells', value=value, space=LatticeSpace(self.n_cells))],
            interactions=[AdditiveRuleInteraction('addition', target='cells')],
        )


SYSTEM = 'unbounded_alphabet_automaton'

blueprint = rrb.Blueprint(
    rrb.Horizontal(
        rrb.Spatial2DView(origin='/log_values', name='log10 of the values'),
        rrb.Spatial2DView(origin='/cells', name='values'),
        column_shares=[3, 2],
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = UnboundedAlphabetAutomatonSystem().prepare().simulate(horizon=np.arange(51), observers=[observer])
values = trajectory.get_lattice('cells.value')
logarithm = np.where(values > 0, np.log10(np.maximum(values, 1)) + 1, 0)
start, steps_run = values.shape[1] // 2, values.shape[0] - 1
triangle = np.zeros((steps_run + 1, 2 * (steps_run + 1)))
for t in range(steps_run + 1):
    triangle[t, steps_run - t : steps_run + t + 2] = np.repeat(logarithm[t, start : start + t + 1], 2)
image = plt.get_cmap('magma')(triangle / triangle.max())[:, :, :3]
observer.recording_.log('log_values', rr.Image((255 * image).astype(np.uint8)), static=True)
observer.recording_.flush()

# %%
# Binomial rows
# -------------
# Row `t` should equal the binomial coefficients `C(t, k)` exactly, centred on the starting cell, so its sum should be
# `2^t` and its largest value `C(t, ⌊t/2⌋) ≈ 2^t √(2 / (π t))`, which already exceeds `10^14` after 50 steps.

steps = np.arange(values.shape[0])
fig, (rows, growth) = plt.subplots(1, 2, figsize=(11, 4))
cells = np.arange(values.shape[1]) - 50
for t in (10, 30, 50):
    rows.semilogy(cells, np.where(values[t] > 0, values[t], np.nan), 'o', markersize=3, label=f'step {t}')
    rows.semilogy(np.arange(t + 1), comb(t, np.arange(t + 1)), 'k', linewidth=0.6)
rows.set_xlabel('cell, from the starting one')
rows.set_ylabel('value')
rows.set_title('Rows of Pascal triangle (lines: C(t, k))')
rows.legend()
growth.semilogy(steps, values.sum(axis=1), 'o', markersize=3, label='row sum')
growth.semilogy(steps, values.max(axis=1), 's', markersize=3, label='largest value')
growth.semilogy(steps, 2.0**steps, 'k', linewidth=0.8, label='$2^t$')
growth.semilogy(steps[1:], 2.0 ** steps[1:] * np.sqrt(2 / (np.pi * steps[1:])), 'k:', label=r'$2^t \sqrt{2 / \pi t}$')
growth.set_xlabel('step t')
growth.set_ylabel('value')
growth.set_title('The alphabet grows without bound')
growth.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the additive automaton over the integers holds the
# binomial coefficients of its step.


def _run(system, until, dt=1, random_state=0):
    """Return the trajectory of a system run with a frame duration, seeding it when it holds no seed."""
    if system.get_params(deep=False).get('random_state', 0) is None:
        system = system.set_params(random_state=random_state)
    return system.prepare().simulate(horizon=np.arange(0.0, until + dt / 2, dt))


check_system(UnboundedAlphabetAutomatonSystem())

values = _run(UnboundedAlphabetAutomatonSystem(n_cells=81), 40).get_values('cells.value')[-1]
np.testing.assert_array_equal(values[40:81], [math.comb(40, k) for k in range(41)])
