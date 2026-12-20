"""
# Hidden Markov source

A hidden chain stays mostly in state 0, with short visits to state 1, and the source emits symbol 0 more often from
state 0, so the emitted symbols, in the second view, follow the hidden state loosely, with errors in both directions.
"""

# %%
# The hidden chain has the transition matrix `[[0.9, 0.1], [0.4, 0.6]]` and emits through `[[0.7, 0.3], [0.2, 0.8]]`
# for 300 steps. The blueprint shows the hidden states and the symbols over the whole run.

from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN

from shared.checks import check_system
from shared.mathematics.sources import CHAIN, MarkovChainInteraction, Matrix
from skcomplex.core.components.elements import Element
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable

EMISSION = ((0.7, 0.3), (0.2, 0.8))


class HiddenMarkovSourceElement(Element):
    """Source of symbols emitted from the states of a hidden Markov chain.

    Args:
        label:
            The label of the source.

        hidden:
            The initial hidden state.

        symbol:
            The initial symbol.
    """

    def __init__(self, label: str, *, hidden: Annotated[float, NN] = 0, symbol: Annotated[float, NN] = 0) -> None:
        super().__init__(label)
        self.hidden = hidden
        self.symbol = symbol


class HiddenMarkovSourceSystem(BaseSystem):
    """A hidden Markov source.

    Its symbols are emitted at random from the states of a hidden Markov chain.

    The hidden state follows the transition matrix `P`, and in hidden state `i` the source emits symbol `j` with
    probability `E_ij`. The frequency of symbol `j` is `Σ_i π_i E_ij` for the stationary distribution `π` of the hidden
    chain, and the symbols alone are not a Markov chain of any finite order in general. The system has the hidden states
    `source.hidden` and the symbols `source.symbol`.

    Args:
        transition:
            The transition matrix `P` of the hidden chain.

        emission:
            The emission matrix `E`, one row per hidden state and one column per symbol.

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
        - Lindgren 2024
    """

    _topics = ('hidden markov system', 'information theory', 'markov chain', 'discrete map')

    def __init__(
        self,
        *,
        transition: Matrix = CHAIN,
        emission: Matrix = EMISSION,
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
        self.transition = transition
        self.emission = emission

    def _build_system(self) -> System:
        """Return the system of the source and its hidden chain."""
        chain = MarkovChainInteraction(
            'chain',
            target='source',
            transition=self.transition,
            emission=self.emission,
            state='hidden',
            observed='symbol',
        )
        return System(self.label, elements=[HiddenMarkovSourceElement('source')], interactions=[chain])


SYSTEM = 'hidden_markov_source'
TRANSITION = np.array([[0.9, 0.1], [0.4, 0.6]])

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.Vertical(
        rrb.TimeSeriesView(origin='/source/hidden', name='hidden state', axis_x=rrb.TimeAxis(view_range=whole_run)),
        rrb.TimeSeriesView(origin='/source/symbol', name='symbol', axis_x=rrb.TimeAxis(view_range=whole_run)),
    ),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = (
    HiddenMarkovSourceSystem(transition=TRANSITION, emission=EMISSION, random_state=0)
    .prepare()
    .simulate(observers=[observer], horizon=299)
)

# %%
# Emission frequencies
# --------------------
# In a longer run of 100000 steps, the share of symbol `j` among the steps in hidden state `i` should match the
# emission probability `E_ij`, and the share of symbol 0 overall should match `0.8 x 0.7 + 0.2 x 0.2 = 0.6` for the
# stationary distribution `(0.8, 0.2)` of the hidden chain.

long = (
    HiddenMarkovSourceSystem(transition=TRANSITION, emission=EMISSION, random_state=1)
    .prepare()
    .simulate(horizon=100000)
)
hidden, symbol = long.get_values('source.hidden')[1:], long.get_values('source.symbol')[1:]
measured = np.array([[np.mean(symbol[hidden == i] == j) for j in (0, 1)] for i in (0, 1)])
fig, ax = plt.subplots(figsize=(6, 4))
positions = np.arange(4)
ax.bar(positions - 0.2, np.ravel(EMISSION), width=0.4, label='emission matrix')
ax.bar(positions + 0.2, measured.ravel(), width=0.4, label='simulation')
ax.set_xticks(positions, ['0 → 0', '0 → 1', '1 → 0', '1 → 1'])
ax.set_xlabel('hidden state → symbol')
ax.set_ylabel('probability')
ax.set_title(f'Emission frequencies, symbol 0 overall: {np.mean(symbol == 0):.3f}')
ax.legend()
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the hidden Markov source emits its symbols at their
# stationary frequency.

check_system(HiddenMarkovSourceSystem(transition=TRANSITION, emission=EMISSION, random_state=0))

# Check that the first symbol has the frequency `0.8 x 0.7 + 0.2 x 0.2 = 0.6`.
symbols = (
    HiddenMarkovSourceSystem(random_state=0).prepare().simulate(horizon=np.arange(100001.0)).get_values('source.symbol')
)
np.testing.assert_allclose(np.mean(symbols == 0), 0.6, rtol=0.0, atol=0.01)
