"""
# Markov source

A two-symbol Markov source stays on symbol 0 for long stretches and leaves symbol 1 quickly, since symbol 0 repeats
with probability 0.9 and symbol 1 with probability 0.6.
"""

# %%
# The source with the transition matrix `[[0.9, 0.1], [0.4, 0.6]]` emits 300 symbols. The blueprint shows the
# sequence of symbols over the whole run.

from collections.abc import Mapping, Sequence
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
import rerun.blueprint as rrb
from sage.all__sagemath_symbolics import NN

from shared.checks import check_system
from shared.mathematics.sources import CHAIN, MarkovChainInteraction, Matrix
from skcomplex.core.analysis import entropy, epsilon_machine
from skcomplex.core.components.elements import Element
from skcomplex.core.engine.backends import BaseBackend
from skcomplex.core.engine.solvers import BaseSolver
from skcomplex.core.engine.viz import RerunObserver
from skcomplex.core.systems import BaseSystem, System
from skcomplex.core.types import Observable


class MarkovSourceElement(Element):
    """Source of symbols `0` to `n - 1`.

    Args:
        label:
            The label of the source.

        symbol:
            The initial symbol.
    """

    def __init__(self, label: str, *, symbol: Annotated[float, NN] = 0) -> None:
        super().__init__(label)
        self.symbol = symbol


class MarkovSourceSystem(BaseSystem):
    """A Markov source.

    Each symbol of the sequence depends on the one before it.

    The symbol after `i` is `j` with probability `P_ij`. The entropy rate of the source is `h = -Σ_i π_i Σ_j P_ij log2
    P_ij` bits per symbol, where `π` is the stationary distribution of the chain, and the block entropies of the
    sequence approach it from above. The system has the symbols `source.symbol`.

    Args:
        transition:
            The transition matrix `P`, one row and one column per symbol, with rows that sum to 1.

        symbol:
            The initial symbol.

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

    _topics = ('markov chain', 'information theory', 'entropy rate', 'discrete map')

    def __init__(
        self,
        *,
        transition: Matrix = CHAIN,
        symbol: int = 0,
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
        self.symbol = symbol

    def _build_system(self) -> System:
        """Return the system of the source and its chain."""
        return System(
            self.label,
            elements=[MarkovSourceElement('source', symbol=self.symbol)],
            interactions=[MarkovChainInteraction('chain', target='source', transition=self.transition)],
        )


SYSTEM = 'markov_source'
TRANSITION = np.array([[0.9, 0.1], [0.4, 0.6]])

whole_run = rrb.TimeRange(start=rrb.TimeRangeBoundary.infinite(), end=rrb.TimeRangeBoundary.infinite())
blueprint = rrb.Blueprint(
    rrb.TimeSeriesView(origin='/source/symbol', name='symbol', axis_x=rrb.TimeAxis(view_range=whole_run)),
    rrb.TimePanel(state='collapsed', timeline='sim_time', play_state='following'),
    rrb.TopPanel(state='hidden'),
    collapse_panels=True,
)
observer = RerunObserver(SYSTEM, save_path=f'{SYSTEM}.rrd', blueprint=blueprint, interval=1)
trajectory = (
    MarkovSourceSystem(transition=TRANSITION, random_state=0).prepare().simulate(observers=[observer], horizon=299)
)

# %%
# Entropy rate
# ------------
# The entropy rate of a Markov source is `h = -sum_i pi_i sum_j P_ij log2 P_ij` for the stationary distribution
# `pi = (0.8, 0.2)`, about 0.569 bits per symbol. The differences `S_m - S_{m-1}` of the block entropies of a longer
# run of 100000 symbols should drop from the entropy of single symbols to `h` at `m = 2` and stay there, since one
# symbol of the past holds all the memory of the source.

symbols = MarkovSourceSystem(transition=TRANSITION, random_state=1).prepare().simulate(horizon=100000)
blocks = entropy(symbols.get_values('source.symbol').astype(int), kind='block', kind_params={'dimension': 8})
entropies = blocks.entropy[0]
stationary = np.array([0.8, 0.2])
rate = -np.sum(stationary[:, None] * TRANSITION * np.log2(TRANSITION))
fig, (sequence, rates) = plt.subplots(1, 2, figsize=(10, 4))
sequence.step(trajectory.times, trajectory.get_values('source.symbol'), where='post')
sequence.set_xlabel('step')
sequence.set_ylabel('symbol')
sequence.set_title('Long stretches of symbol 0')
rates.plot(range(1, 9), np.diff(entropies), 'o-', label='$S_m - S_{m-1}$')
rates.axhline(rate, linestyle='--', color='black', label=f'entropy rate {rate:.3f} bits')
rates.set_xlabel('block length m')
rates.set_ylabel('bits per symbol')
rates.set_title('Block entropies reach the entropy rate')
rates.legend()
fig.tight_layout()
plt.show()

# %%
# Causal states
# -------------
# Causal-state splitting groups the pasts of the source by the law of the next symbol. The last symbol fixes that law,
# so the ε-machine should have two causal states, one per symbol, visited 80 and 20 percent of the time. Its
# statistical complexity is then the entropy of `pi`, about 0.722 bits, and its entropy rate is `h`.

source = symbols.get_values('source.symbol').astype(int)
machine = epsilon_machine(source, max_length=3)
labels = [f'last symbol {state[0][-1]}' for state in machine.histories]
fig, occupancy = plt.subplots(figsize=(5, 4))
occupancy.bar(labels, machine.stationary)
occupancy.set_ylabel('fraction of time')
occupancy.set_title(
    f'{len(machine.histories)} causal states, $C_\\mu$ = {machine.statistical_complexity:.3f} bits, '
    f'$h_\\mu$ = {machine.entropy_rate:.3f} bits',
    fontsize=10,
)
fig.tight_layout()
plt.show()


# %%
# Checks
# ------
# The system works as every system of the library must, and the Markov source has the entropy rate of its chain.

TWO_STATE = ((0.9, 0.1), (0.4, 0.6))


check_system(MarkovSourceSystem(transition=TRANSITION, random_state=0))

# Check that the entropy rate estimated from block entropies is 0.569 bits.
symbols = (
    MarkovSourceSystem(transition=TWO_STATE, random_state=0)
    .prepare()
    .simulate(horizon=np.arange(100001.0))
    .get_values(
        'source.symbol',
    )
)
rate = entropy(symbols.astype(int), kind='rate', kind_params={'dimension': 8}).entropy[0]
np.testing.assert_allclose(rate, 0.569, rtol=0.0, atol=0.01)
