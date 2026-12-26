"""Test the reconstruction of ε-machines against processes with known causal states."""

from functools import cache
from types import SimpleNamespace

import numpy as np
import pytest
from sage.all__sagemath_symbolics import Expression

from skcomplex.analysis import EpsilonMachineResult, epsilon_machine
from skcomplex.components.elements import Element
from skcomplex.components.laws import DynamicLaw
from skcomplex.components.laws.terms import BaseTerm
from skcomplex.components.laws.utils import draw, where
from skcomplex.errors import AnalysisError
from skcomplex.systems import System

from ..conftest import DrawingInteraction

EVEN_TRANSITION = ((0.5, 0.5, 0.0), (0.0, 0.0, 1.0), (0.5, 0.5, 0.0))
EVEN_EMISSION = ((0.0, 1.0), (1.0, 0.0), (1.0, 0.0))
MARKOV_TRANSITION = ((0.9, 0.1), (0.4, 0.6))


def _draw_row(name: str, matrix: tuple[tuple[float, ...], ...], value: Expression) -> Expression:
    """Return the index drawn from the row of a matrix that a value selects."""
    weights = [
        sum(where(value == row, matrix[row][column], 0) for row in range(len(matrix)))
        for column in range(len(matrix[0]))
    ]
    return draw(name, 'categorical', weights=weights)


def _even_laws(s: SimpleNamespace) -> list[BaseTerm]:
    """Return the next hidden state of the even process and the symbol it emits."""
    hidden = _draw_row('chain_hidden', EVEN_TRANSITION, s.target.hidden)
    return [
        DynamicLaw(target=s.target.hidden, update=hidden),
        DynamicLaw(target=s.target.symbol, update=_draw_row('chain_symbol', EVEN_EMISSION, hidden)),
    ]


def _machine(symbols: object, max_length: int) -> EpsilonMachineResult:
    """Return the run ε-machine of a series of symbols."""
    return epsilon_machine(symbols, max_length=max_length)


def _golden_mean(steps: int, seed: int) -> np.ndarray:
    """Return the golden mean process, fair bits after a 1 and always a 1 after a 0."""
    rng = np.random.default_rng(seed)
    symbols = np.ones(steps, dtype=np.int64)
    draws = rng.random(steps)
    for t in range(1, steps):
        symbols[t] = 1 if symbols[t - 1] == 0 else int(draws[t] < 0.5)
    return symbols


def _markov_source(steps: int, seed: int) -> np.ndarray:
    """Return a two-symbol Markov chain that repeats 0 with probability 0.9 and 1 with probability 0.6."""
    rng = np.random.default_rng(seed)
    symbols = np.zeros(steps, dtype=np.int64)
    draws = rng.random(steps)
    for t in range(1, steps):
        symbols[t] = int(draws[t] < MARKOV_TRANSITION[symbols[t - 1]][1])
    return symbols


@cache
def _even_process() -> np.ndarray:
    """Return 50,000 symbols of the even process, whose runs of 0 between two 1s have even lengths."""
    chain = DrawingInteraction('chain', roles={'target': 'source'}, laws=_even_laws)
    source = System(
        elements=[Element('source', values={'hidden': 0, 'symbol': 0})],
        interactions=[chain],
        random_state=1894,
    )
    return np.ravel(source.prepare().simulate(horizon=50000).get_values('source.symbol')).astype(int)


def _state_of(machine: EpsilonMachineResult, history: tuple[int, ...]) -> int:
    """Return the number of the causal state that holds a history."""
    return next(number for number, state in enumerate(machine.histories) if history in state)


def test_epsilon_machine_golden_mean_process():
    """Test that the golden mean process has two causal states and a statistical complexity of 0.918 bits."""
    machine = _machine(_golden_mean(100_000, 0), 4)
    assert len(machine.histories) == 2
    assert machine.statistical_complexity == pytest.approx(0.918, abs=0.01)
    assert machine.entropy_rate == pytest.approx(2 / 3, abs=0.01)
    after_zero = next(number for number, state in enumerate(machine.histories) if state[0][-1] == 0)
    assert machine.probabilities[after_zero].tolist() == [0.0, 1.0]
    assert machine.transitions[after_zero, 0] == -1


def test_epsilon_machine_fair_coin_has_one_state():
    """Test that fair coin flips have one causal state, no statistical complexity, and one bit of entropy rate."""
    machine = _machine(np.random.default_rng(1).integers(0, 2, 50_000), 3)
    assert len(machine.histories) == 1
    assert machine.statistical_complexity == pytest.approx(0.0)
    assert machine.entropy_rate == pytest.approx(1.0, abs=0.01)
    assert machine.transitions.tolist() == [[0, 0]]


def test_epsilon_machine_period_three():
    """Test that a period-three sequence of letters has three states visited in a cycle."""
    machine = _machine(list('aab') * 500, 3)
    assert machine.alphabet.tolist() == ['a', 'b']
    assert len(machine.histories) == 3
    assert machine.statistical_complexity == pytest.approx(np.log2(3), abs=1e-3)
    assert machine.entropy_rate == pytest.approx(0.0)


def test_epsilon_machine_rejects_long_histories():
    """Test that a longest history with one older symbol as long as the series, or below one symbol, raises an error."""
    with pytest.raises(AnalysisError, match='longest history'):
        _machine([0, 1, 0], 3)
    with pytest.raises(AnalysisError, match=r'max_length \+ 1 = 4'):
        _machine([0, 1, 0, 1], 3)
    with pytest.raises(AnalysisError, match='max_length=0'):
        epsilon_machine([0, 1], max_length=0)


def test_epsilon_machine_reads_one_series():
    """Test that a source of two series raises an error asking to select one."""
    with pytest.raises(AnalysisError, match='one series'):
        epsilon_machine(np.zeros((10, 2)))


@pytest.mark.slow
@pytest.mark.parametrize('max_length', [2, 3, 4, 5, 6])
def test_epsilon_machine_even_process(max_length: int):
    """Test that the even process has two causal states, 0.918 bits of complexity, and 2/3 bit of entropy rate."""
    machine = _machine(_even_process(), max_length)
    assert len(machine.histories) == 2
    assert machine.statistical_complexity == pytest.approx(0.918, abs=0.01)
    assert machine.entropy_rate == pytest.approx(2 / 3, abs=0.01)


@pytest.mark.slow
def test_epsilon_machine_drops_unsynchronized_histories():
    """Test that the all-zeros history of the even process is dropped and every other history is kept."""
    symbols = _even_process()
    windows = np.lib.stride_tricks.sliding_window_view(symbols[:-1], 4)
    observed = {tuple(int(symbol) for symbol in window) for window in windows}
    machine = _machine(symbols, 4)
    kept = {history for state in machine.histories for history in state}
    assert kept == observed - {(0, 0, 0, 0)}


@pytest.mark.slow
def test_epsilon_machine_follows_longer_histories():
    """Test that the even histories 100 and 001 share a state and reach the odd state on a 0."""
    machine = _machine(_even_process(), 3)
    even = _state_of(machine, (1, 0, 0))
    assert _state_of(machine, (0, 0, 1)) == even
    assert machine.transitions[even, 0] == _state_of(machine, (0, 1, 0))


def test_epsilon_machine_markov_source_keeps_two_states():
    """Test that a two-state Markov source keeps two causal states visited 80 and 20 percent of the time."""
    machine = _machine(_markov_source(100_000, 1), 3)
    assert len(machine.histories) == 2
    by_last = {state[0][-1]: visits for state, visits in zip(machine.histories, machine.stationary, strict=True)}
    assert by_last[0] == pytest.approx(0.8, abs=0.01)
    assert by_last[1] == pytest.approx(0.2, abs=0.01)
